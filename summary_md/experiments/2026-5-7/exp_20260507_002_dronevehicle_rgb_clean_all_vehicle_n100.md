# exp_20260507_002_dronevehicle_rgb_clean_all_vehicle_n100

## Purpose

Run the first DroneVehicle external validation step after the `n=20` smoke
calibration: evaluate raw DroneVehicle RGB with fair all-vehicle prediction
mapping on 100 images, without adding synthetic degradation in code.

This checks whether the low `n=20` recall was representative and whether
`B2/B3` still help on a larger raw/no-added-degradation real-UAV vehicle
sample.

## Hypothesis

The `n=20` smoke likely overestimated the recall problem because it used the
first sorted 20 images. With all-vehicle prediction mapping, `B0` recall should
increase on `n=100`, but `B3` should still trade precision for recall.

## Setup

- Device: Jetson Orin NX
- Runtime device: `cuda:0`
- Weights: `weights/best.pt`
- Weight class map: VisDrone-style
  - `3=car`
  - `4=van`
  - `5=truck`
  - `8=bus`
- Dataset: `data/dronevehicle_yolo/`
- Raw source: `data/DroneVehicle_raw/val/val/valimg` and `vallabel`
- Split: `val`
- GT class: `0=vehicle`
- Pred / target classes: `3 4 5 8` merged as vehicle
- Scenario argument: `clean`
- Scenario meaning: raw DroneVehicle RGB with no added synthetic degradation
- Max images: `100`
- Runs: `1`
- Split-feature actions: skipped with `--skip-split`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/20260507_dronevehicle_rgb_clean_all_vehicle_pred_best_n100 \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
  --runs 1 \
  --skip-split
```

## Output

```text
outputs/backend_review/20260507_dronevehicle_rgb_clean_all_vehicle_pred_best_n100/
```

Generated files:

```text
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
cost_quality_summary.csv
task_winner_map.csv
```

Run summary:

- candidate rows: `600`
- backend review rows: `400`
- scale eval rows: `4`
- skipped missing GT: `0`

## Key Metrics

| Action | F1 | Precision | Recall | Small Recall | Small AP50 | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 0.736879 | 43.619214 | 1088.270000 |
| B1 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 0.775586 | 43.219396 | 1296.290000 |
| B2 | 0.711809 | 0.734899 | 0.690126 | 0.696544 | 0.642856 | 48.446527 | 4156.990000 |
| B3 | 0.781011 | 0.759682 | 0.803571 | 0.809935 | 0.719187 | 48.586459 | 4156.990000 |

Count metrics:

| Action | GT | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| B0 | 952 | 708 | 104 | 244 |
| B1 | 952 | 708 | 104 | 244 |
| B2 | 952 | 657 | 237 | 295 |
| B3 | 952 | 765 | 242 | 187 |

Task winner map:

| Preference | Winner |
| --- | --- |
| latency-first | B1 |
| small-object-first | B0 |
| balanced-detection | B1 |

## Interpretation

The `n=100` raw/no-added-degradation result changes the interpretation of the
`n=20` smoke.

Confirmed:

- The first 20 sorted DroneVehicle images were not representative. With the same
  all-vehicle mapping, `B0` recall rises from `0.446154` at `n=20` to
  `0.743697` at `n=100`.
- Under fair vehicle mapping, `weights/best.pt` is usable on this raw
  DroneVehicle RGB subset, but this does not yet separate night/dark or other
  real-degradation subsets.
- `B3` improves recall over `B0`: overall recall `+0.059874`, small recall
  `+0.059395`, and false negatives drop from `244` to `187`.
- The recall gain is not free. `B3` increases false positives from `104` to
  `242`, so F1 drops from `0.802721` to `0.781011`.
- `B2` is too aggressive here and is worse than both `B0` and `B3` on F1 and
  recall.
- `B1` has identical count metrics to `B0`, but higher small AP50. It does not
  change final TP/FP/FN at the default evaluation threshold.

Current conclusion:

> On raw DroneVehicle RGB with fair all-vehicle mapping, `weights/best.pt` is
> not catastrophically mismatched. The backend augmentation strategy remains a
> recall-first option, but the balanced raw/no-added-degradation winner is still
> the base detector / low-conf proposal output rather than fused augmentation.

## Failed Attempts / Caveats

- This run uses `--degradation-scenario clean`, which means no added synthetic
  degradation. It does not imply that DroneVehicle images are all clean-weather
  or daylight images.
- The dataset is still evaluated through axis-aligned boxes converted from
  DroneVehicle polygon annotations.
- The first `100` sorted images may still be biased by DroneVehicle file order.
  A full split or randomized fixed subset should be used before final claims.
- IR images remain unused.

## Decision

Use the all-vehicle mapping for DroneVehicle:

```text
--gt-category-id 0
--pred-class-id 3
--target-class-ids 3 4 5 8
```

For this raw/no-added-degradation DroneVehicle RGB subset:

- use `B0/B1` as balanced baselines
- use `B3` only as recall-first backend augmentation
- do not use `B2` as a clean-scene policy candidate

## Next Actions

- [x] Run DroneVehicle RGB raw/no-added-degradation all-vehicle `n=100`.
- [ ] Run confidence-threshold sweep under the same mapping.
- [ ] Run resolution sweep under the same mapping.
- [ ] Separate or sample DroneVehicle lighting subsets if metadata can identify
  day/night/dark-night groups.
- [ ] Repeat the formal matrix after choosing the fair detector/evaluation
  setting.
