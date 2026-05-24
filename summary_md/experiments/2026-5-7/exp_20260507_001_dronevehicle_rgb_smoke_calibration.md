# exp_20260507_001_dronevehicle_rgb_smoke_calibration

## Purpose

Add DroneVehicle RGB validation data as an external real-UAV vehicle dataset and
run small CUDA smoke checks to diagnose why `weights/best.pt` has low recall on
this dataset.

This experiment answers:

- whether the raw DroneVehicle RGB validation split is usable by the current
  YOLO-style backend-fusion pipeline
- whether low recall is mainly caused by category mapping, detector/domain gap,
  or both
- whether `B2/B3` still recover recall on this external dataset

## Hypothesis

`weights/best.pt` is fine-tuned on VisDrone-style data, so clean DroneVehicle
RGB recall should be lower than in-distribution VisDrone recall. The first smoke
may be further depressed because DroneVehicle GT merges `car/truck/bus/van`
style vehicles while the original evaluation only used VisDrone `car=3`
predictions.

## Setup

- Device: Jetson Orin NX
- Runtime device: `cuda:0`
- Weights: `weights/best.pt`
- Weight class map: VisDrone-style
  - `3=car`
  - `4=van`
  - `5=truck`
  - `8=bus`
- Raw dataset: `data/DroneVehicle_raw/val/val/`
- RGB image source: `valimg`
- RGB label source: `vallabel`
- Converted all-vehicle GT: `data/dronevehicle_yolo/`
- Converted car-only GT: `data/dronevehicle_car_yolo/`
- Split: `val`
- Scenario: `clean`
- Max images: `20`
- Runs: `1`
- Split-feature actions: skipped with `--skip-split`

## Dataset Preparation

The raw validation split was scanned before conversion:

- RGB images: `1469`
- RGB labels: `1469`
- image size: `840x712`
- RGB image mode: all readable as `RGB`
- XML box formats: mixed `polygon` and `bndbox`
- RGB XML objects: `22463`
- empty XMLs: `27`
- missing-box objects: `1`
- out-of-bounds boxes needing clip: `1`

The converter was added in:

```text
scripts/convert_dronevehicle_to_yolo.py
```

It converts DroneVehicle XML `polygon` / `bndbox` boxes to axis-aligned YOLO
labels and writes a single target class:

```text
0=vehicle
```

All-vehicle conversion:

```bash
python scripts/convert_dronevehicle_to_yolo.py \
  --source-root data/DroneVehicle_raw/val/val \
  --output-root data/dronevehicle_yolo \
  --split val \
  --modality rgb \
  --class-scope all_vehicle \
  --image-mode symlink
```

Result:

- images: `1469`
- labels: `1469`
- boxes: `22462`
- empty labels: `27`
- skipped missing-box objects: `1`
- clipped boxes: `1`

Car-only conversion:

```bash
python scripts/convert_dronevehicle_to_yolo.py \
  --source-root data/DroneVehicle_raw/val/val \
  --output-root data/dronevehicle_car_yolo \
  --split val \
  --modality rgb \
  --class-scope car_only \
  --image-mode symlink
```

Result:

- images: `1469`
- labels: `1469`
- boxes: `18965`
- empty labels: `108`
- skipped non-car objects: `3497`
- skipped missing-box objects: `1`

## Commands

### Original Smoke: All Vehicle GT + Car Prediction Only

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/dronevehicle_rgb_clean_best_n20_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images 20 \
  --runs 1 \
  --skip-split
```

### Calibration 1: Car-Only GT + Car Prediction

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_car_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/dronevehicle_rgb_clean_car_only_gt_best_n20_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_car_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images 20 \
  --runs 1 \
  --skip-split
```

### Calibration 2: All Vehicle GT + Merged Vehicle Prediction

The evaluation script was extended to support multi-class prediction merge via
`--target-class-ids`. Here, VisDrone `car/van/truck/bus` predictions are treated
as one DroneVehicle `vehicle` target.

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/dronevehicle_rgb_clean_all_vehicle_pred_best_n20_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 20 \
  --runs 1 \
  --skip-split
```

## Outputs

Converted datasets:

```text
data/dronevehicle_yolo/
data/dronevehicle_car_yolo/
```

Smoke outputs:

```text
outputs/backend_review_smoke/dronevehicle_rgb_clean_best_n20_cuda/
outputs/backend_review_smoke/dronevehicle_rgb_clean_car_only_gt_best_n20_cuda/
outputs/backend_review_smoke/dronevehicle_rgb_clean_all_vehicle_pred_best_n20_cuda/
```

Each smoke output contains:

```text
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
cost_quality_summary.csv
task_winner_map.csv
```

## Key Metrics

### Recall Calibration Summary

| Setting | Action | F1 | Recall | Small Recall | Mean Payload Bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| all vehicle GT + car pred | B0 | 0.463320 | 0.307692 | 0.312500 | 486.050000 |
| all vehicle GT + car pred | B1 | 0.463320 | 0.307692 | 0.312500 | 736.400000 |
| all vehicle GT + car pred | B2 | 0.563574 | 0.420513 | 0.427083 | 2372.050000 |
| all vehicle GT + car pred | B3 | 0.581081 | 0.441026 | 0.447917 | 2372.050000 |
| car-only GT + car pred | B0 | 0.495652 | 0.343373 | 0.343373 | 486.050000 |
| car-only GT + car pred | B1 | 0.495652 | 0.343373 | 0.343373 | 736.400000 |
| car-only GT + car pred | B2 | 0.603053 | 0.475904 | 0.475904 | 2372.050000 |
| car-only GT + car pred | B3 | 0.621723 | 0.500000 | 0.500000 | 2372.050000 |
| all vehicle GT + vehicle pred | B0 | 0.604167 | 0.446154 | 0.437500 | 662.100000 |
| all vehicle GT + vehicle pred | B1 | 0.604167 | 0.446154 | 0.437500 | 980.450000 |
| all vehicle GT + vehicle pred | B2 | 0.660606 | 0.558974 | 0.552083 | 3118.500000 |
| all vehicle GT + vehicle pred | B3 | 0.680723 | 0.579487 | 0.572917 | 3118.500000 |

### Count Metrics

Original all-vehicle GT + car-only prediction:

| Action | GT | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 195 | 60 | 4 | 135 | 0.937500 | 0.307692 |
| B3 | 195 | 86 | 15 | 109 | 0.851485 | 0.441026 |

Car-only GT + car-only prediction:

| Action | GT | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 166 | 57 | 7 | 109 | 0.890625 | 0.343373 |
| B3 | 166 | 83 | 18 | 83 | 0.821782 | 0.500000 |

All-vehicle GT + merged vehicle prediction:

| Action | GT | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 195 | 87 | 6 | 108 | 0.935484 | 0.446154 |
| B3 | 195 | 113 | 24 | 82 | 0.824818 | 0.579487 |

## Interpretation

The low original recall has two causes.

First, category mapping was unfair for DroneVehicle all-vehicle GT. The original
run evaluated only VisDrone `car=3` predictions against DroneVehicle
`car/truck/bus/van/freight` GT. When prediction classes `3/4/5/8` are merged,
`B0` recall improves from `0.307692` to `0.446154`, and `B3` recall improves
from `0.441026` to `0.579487`.

Second, category mapping does not fully explain the low recall. In the car-only
calibration, `B0` recall is still only `0.343373` on clean DroneVehicle RGB.
This supports the current concern that `weights/best.pt` has a clear external
domain gap on DroneVehicle.

`B3` remains useful as a recall-oriented backend augmentation mechanism in all
three checks:

- original: `+0.133334` recall over `B0`
- car-only GT: `+0.156627` recall over `B0`
- merged vehicle prediction: `+0.133333` recall over `B0`

However, these are `n=20` smoke results. They validate wiring and diagnosis;
they do not establish a formal DroneVehicle policy conclusion.

## Failed Attempts / Caveats

- The first CUDA smoke failed in the default Codex sandbox with
  `NvRmMemInitNvmap failed` because Jetson GPU device nodes were hidden. The
  same command succeeded outside the restricted sandbox with `cuda:0`.
- DroneVehicle IR data was not used. This experiment intentionally keeps the
  current RGB YOLO pipeline separate from IR domain differences.
- The evaluation uses axis-aligned boxes converted from DroneVehicle polygons.
  This is appropriate for the current YOLO evaluator but loses oriented-box
  detail.
- The sample is only the first `20` sorted validation images. It is a smoke and
  calibration check, not a full external validation.

## Code / Test Changes

Added:

```text
scripts/convert_dronevehicle_to_yolo.py
tests/test_dronevehicle_converter.py
tests/test_scale_aware_eval.py
```

Extended:

```text
scripts/run_backend_review_experiment.py
scripts/eval_phase2_scale_aware_gt.py
```

Validation:

```bash
python -m py_compile \
  scripts/convert_dronevehicle_to_yolo.py \
  scripts/eval_phase2_scale_aware_gt.py \
  scripts/run_backend_review_experiment.py

env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_dronevehicle_converter.py \
  tests/test_scale_aware_eval.py
```

Result:

```text
6 passed
```

## Decision

Use merged all-vehicle evaluation for DroneVehicle vehicle-level external
validation:

```text
--gt-category-id 0
--pred-class-id 3
--target-class-ids 3 4 5 8
```

Keep car-only GT as a diagnostic calibration, not as the main DroneVehicle
vehicle benchmark.

Treat current DroneVehicle recall as evidence of external-domain sensitivity of
`weights/best.pt`, while still noting that backend augmentation recovers recall
relative to `B0`.

## Next Actions

- [x] Scan DroneVehicle RGB validation data.
- [x] Convert DroneVehicle RGB all-vehicle GT to YOLO format.
- [x] Convert DroneVehicle RGB car-only diagnostic GT to YOLO format.
- [x] Run original `n=20` CUDA smoke.
- [x] Run car-only GT calibration smoke.
- [x] Run merged vehicle prediction calibration smoke.
- [ ] Run merged all-vehicle DroneVehicle formal validation with larger `N`.
- [ ] Compare DroneVehicle clean/night subsets if metadata or filename grouping
  can separate lighting conditions.
- [ ] Decide whether to fine-tune or calibrate a detector on DroneVehicle before
  using it for final predictor/guard claims.
