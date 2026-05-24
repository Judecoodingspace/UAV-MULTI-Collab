# M3OT Dataset Smoke

## Why This Note Exists

Record the first successful M3OT dataset connection in the migrated Jetson
workspace so future sessions can reuse the paths, class mapping, and smoke
command without rediscovering the dataset layout.

## Background

The user downloaded and uploaded the M3OT archive to the Jetson. The archive is
kept outside the repo and the project uses a soft link.

## Confirmed Conclusions

- Raw dataset path: `/home/nvidia/datasets/M3OT_raw/M3OT`
- Archive path: `/home/nvidia/datasets/archives/M3OT.zip`
- Project link: `data/M3OT -> /home/nvidia/datasets/M3OT_raw/M3OT`
- Decompressed raw size: about `12G`
- Archive size: about `11G`
- M3OT RGB validation COCO category for vehicle is `category_id=1`.
- `weights/best.pt` was evaluated as a VisDrone-style all-vehicle predictor
  using prediction classes `3 4 5 8`.
- The smoke was run outside the restricted Codex sandbox because Jetson CUDA
  device nodes are hidden in the sandbox.

## Effective Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_1_rgb_val_n20_best_vehicle_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-coco data/M3OT/Annotations/1/rgb/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 20 \
  --runs 1 \
  --skip-split \
  --use-b2-recall-action-id \
  --use-b3-tuned-action-id \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --augment-conflict-iou-thres 0.40
```

## Key Metrics

Output:

```text
outputs/backend_review_smoke/m3ot_1_rgb_val_n20_best_vehicle_cuda/
```

| Action | F1 | Precision | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.874459 | 0.909910 | 0.841667 | 0.841667 | 43.869562 | 767.450000 |
| B1 | 0.874459 | 0.909910 | 0.841667 | 0.841667 | 43.404461 | 920.650000 |
| B2_RECALL | 0.916996 | 0.872180 | 0.966667 | 0.966667 | 47.691688 | 2894.650000 |
| B3_TUNED | 0.891667 | 0.891667 | 0.891667 | 0.891667 | 47.753200 | 2894.650000 |

## Failed Attempts

The same command failed inside the restricted Codex sandbox with:

```text
NvRmMemInitNvmap failed
RuntimeError: CUDA unknown error
```

This matches the known Jetson sandbox device-node issue and does not indicate
that CUDA is broken.

## Current State

The current smoke still uses the existing virtual multi-view B2/B3 pipeline on
M3OT images. It validates dataset pathing, COCO GT evaluation, class mapping,
and CUDA inference. It does not yet use true M3OT cross-source fusion between
physical sources `1` and `2`.

## Real-Source Adapter Update

Added:

```text
scripts/run_m3ot_real_source_smoke.py
summary_md/experiments/2026-5-17/exp_20260517_001_m3ot_real_source_image_space_fusion.md
```

The adapter aligns M3OT frames by filename and treats `1/rgb` and `2/rgb` as
separate `source_id` values. It reuses the existing B2_RECALL / B3_TUNED
backend fusion logic.

Key n100 result with `m3ot_1_rgb` as the base source:

| Action | F1 | Precision | Recall | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.898551 | 0.911765 | 0.885714 | 45 | 60 |
| B2_RECALL | 0.403997 | 0.261677 | 0.885714 | 1312 | 60 |
| B3_TUNED | 0.898551 | 0.911765 | 0.885714 | 45 | 60 |

Conclusion: the adapter works, and `weights/best.pt` detects M3OT vehicles, but
raw image-space association across M3OT source `1` and `2` is not a valid final
fusion method. B2_RECALL creates many false positives because the second
source's boxes are not transformed into the base source coordinate frame.
B3_TUNED stays safe by rejecting additions, but therefore gives no gain.

## GT Alignment Diagnosis Update

Added:

```text
scripts/analyze_m3ot_source_alignment.py
summary_md/experiments/2026-5-17/exp_20260517_002_m3ot_source_gt_alignment.md
```

Result for `1/rgb/val/1-08` versus `2/rgb/val/2-08`:

- Frames: `600`
- Frames with shared GT IDs: `551`
- Same-frame same-track GT pairs: `4530`
- Shared over source A frame-counted IDs: `0.789474`
- Shared over source B frame-counted IDs: `0.563223`
- Same-target GT IoU p50/p90: `0.000000 / 0.000000`
- Same-target normalized center-distance p50/p90: `11.347428 / 21.202665`
- Current B2/B3 image-space rule pass rate on same-target GT pairs: `0.000000`

Conclusion: `1/rgb` and `2/rgb` do represent many of the same targets, but not
in a shared image coordinate frame. The previous B2_RECALL false-positive
explosion is explained by coordinate misalignment. Future real-source M3OT
fusion needs geometry-aware or appearance-assisted association.

## RGB/IR Alignment and Fusion Update

Added:

```text
summary_md/experiments/2026-5-17/exp_20260517_003_m3ot_rgb_ir_alignment_and_fusion.md
```

Same-source RGB/IR is better aligned than cross-UAV RGB/RGB:

| Pair | Shared Pairs | IoU p50 | Norm Center Dist p50 | Current Rule Pass Rate |
| --- | ---: | ---: | ---: | ---: |
| `1/rgb` vs `1/ir` | 5402 | 0.203581 | 0.419871 | 0.394669 |
| `2/rgb` vs `2/ir` | 7618 | 0.083880 | 0.609048 | 0.199921 |
| `1/rgb` vs `2/rgb` | 4530 | 0.000000 | 11.347428 | 0.000000 |

However, the current B2/B3 rules still do not produce a useful RGB/IR fusion
result with `weights/best.pt`:

- `1/rgb` base: B2_RECALL recall improves only `0.885714 -> 0.895238`, but FP
  increases `45 -> 365` and F1 drops `0.898551 -> 0.691176`.
- `2/rgb` base: B2_RECALL reduces both recall and F1.
- B3_TUNED mostly stays at B0 or slightly harms precision.

Conclusion: RGB/IR remains a more promising real-data direction, but it needs
modality-aware calibration, stricter fusion thresholds, or a detector trained
for M3OT RGB/IR before it can support a positive semantic-fusion claim.

## IR-Only Detection Update

Added:

```text
summary_md/experiments/2026-5-17/exp_20260517_004_m3ot_ir_only_detection.md
```

Result with `weights/best.pt` on first 100 M3OT IR val frames:

| Source | Action | F1 | Precision | Recall | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1/ir` | B0 | 0.000000 | 0.000000 | 0.000000 | 0 | 521 | 4269 |
| `1/ir` | B2_RECALL | 0.000745 | 0.001818 | 0.000468 | 2 | 1098 | 4267 |
| `2/ir` | B0 | 0.356543 | 0.400222 | 0.321460 | 361 | 541 | 762 |
| `2/ir` | B2_RECALL | 0.308680 | 0.248640 | 0.406946 | 457 | 1381 | 666 |
| `2/ir` | B3_TUNED | 0.361823 | 0.387589 | 0.339270 | 381 | 602 | 742 |

Conclusion: the current VisDrone-style `best.pt` is not a reliable M3OT IR
detector. `1/ir` essentially fails, and `2/ir` is weak. This explains why RGB/IR
fusion produced too many false positives. Do not run a broad RGB/IR fusion
sweep with this checkpoint as if IR proposals are trustworthy; first calibrate
or fine-tune IR detection.

## IR GT Visual Check Update

Added:

```text
scripts/visualize_m3ot_mot_gt.py
summary_md/experiments/2026-5-17/exp_20260517_005_m3ot_ir_gt_visual_check.md
```

Output:

```text
outputs/m3ot_visual_check/exp_20260517_005_1_ir_gt_visual_check/
```

Manual inspection of selected overlays, including frames `200`, `300`, and
`500`, showed GT boxes placed on visible vehicles. The sampled CSV summary
reported `n_out_of_bounds=0` for selected frames with GT. This makes a
path/label mismatch unlikely; the `1/ir` zero-TP result is best treated as
model/domain mismatch.

## YOLO Conversion Update

Added:

```text
scripts/convert_m3ot_coco_to_yolo.py
scripts/convert_m3ot_mot_to_yolo.py
summary_md/experiments/2026-5-17/exp_20260517_006_m3ot_yolo_conversion.md
```

Accepted dataset:

```text
data/m3ot_yolo_vehicle_mot/
data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml
```

The COCO-derived conversion exposed stale path issues for `1/ir`; use the
MOT-derived conversion for training.

MOT-derived dataset summary:

| Split | Images |
| --- | ---: |
| train | 17261 |
| val | 2400 |

Validation:

- label files: `19661`
- nonempty label files: `19611`
- boxes: `249826`
- bad labels: `0`

Use this YAML for future fine-tuning:

```text
data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml
```

During the first fine-tune smoke, the dataset lists were corrected so
`train.txt` and `val.txt` point to the YOLO symlink image paths under
`data/m3ot_yolo_vehicle_mot/images/...`. This is required because Ultralytics
derives label paths from the image path by replacing `/images/` with
`/labels/`.

## Fine-Tune Smoke Update

Added:

```text
summary_md/experiments/2026-5-17/exp_20260517_007_m3ot_detector_finetune_smoke.md
```

Output:

```text
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/
```

The one-epoch smoke used a balanced subset with `256` train images and `128`
validation images from `data/m3ot_yolo_vehicle_mot`. It ran on `cuda:0` with
`weights/best.pt` as the starting checkpoint and saved:

```text
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/weights/best.pt
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/weights/last.pt
```

Validation on the smoke subset:

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.64958 | 0.73750 | 0.68183 | 0.34960 |

Conclusion: the YOLO fine-tuning chain now works on the Jetson. This checkpoint
is only a smoke artifact; use a longer balanced M3OT run before claiming detector
quality or revisiting RGB/IR semantic fusion.

## Balanced Fine-Tune Update

Added:

```text
scripts/build_m3ot_yolo_balanced_subset.py
summary_md/experiments/2026-5-18/exp_20260518_001_m3ot_balanced_finetune_eval.md
```

Output:

```text
outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/
outputs/backend_review_smoke/exp_20260518_001_m3ot_*_balanced_ft_cuda/
```

The run trained for `3` epochs on `4096` balanced train images
(`1024` each from `1_rgb`, `1_ir`, `2_rgb`, `2_ir`) and validated on `800`
balanced images. Final aggregate val metrics were:

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.821 | 0.793 | 0.804 | 0.463 |

Per-source `B0` n100 result versus original `weights/best.pt`:

| Source | Precision Old -> New | Recall Old -> New | F1 Old -> New |
| --- | ---: | ---: | ---: |
| `1/rgb` | 0.911765 -> 0.964072 | 0.885714 -> 0.920000 | 0.898551 -> 0.941520 |
| `2/rgb` | 0.642353 -> 0.834586 | 0.734529 -> 0.597309 | 0.685356 -> 0.696289 |
| `1/ir` | 0.000000 -> 0.000000 | 0.000000 -> 0.000000 | 0.000000 -> 0.000000 |
| `2/ir` | 0.400222 -> 0.905405 | 0.321460 -> 0.477293 | 0.356543 -> 0.625073 |

Correction from `exp_20260518_002`: the apparent `1/ir` zero-TP result was due
to stale COCO GT, not detector failure. `data/M3OT/Annotations/1/ir/val_cocoformat.json`
points to `1-09T`, while the evaluated stream is `1-08T`. With MOT-derived
sequence-local GT, `1/ir` B0 on all 600 frames is precision `0.806674`, recall
`0.750803`, F1 `0.777737`.

Conclusion: balanced fine-tuning helps overall and makes both IR streams usable,
but M3OT IR evaluation must use verified sequence-local GT. Do not use the
stale `1/ir` val COCO file for `1-08T`.

## Next Actions

- [x] Build an M3OT real-source adapter that treats synchronized `1/rgb` and
      `2/rgb` frames as separate `source_id` values.
- [x] Run an n100 M3OT image-space real-source smoke after the adapter is
      available.
- [x] Decide that raw image-space association is not sufficient for M3OT
      cross-source fusion.
- [x] Verify that `1/rgb` and `2/rgb` share many same-frame same-track targets.
- [ ] Inspect M3OT metadata/paper for camera geometry or calibration support.
- [x] Test same-source RGB/IR pairing if it is better aligned than source
      `1/rgb` versus `2/rgb`.
- [x] Inspect IR-only B0/B1 quality with IR GT.
- [x] Inspect M3OT `1/ir` images/labels to rule out path or label pairing
      issues.
- [x] Convert M3OT RGB/IR vehicle data to YOLO format for fine-tuning.
- [x] Run a one-epoch M3OT detector fine-tune smoke.
- [x] Run a longer balanced M3OT detector fine-tune.
- [x] Diagnose the remaining `1/ir` zero-TP failure; it was a stale COCO GT
      mismatch.
- [ ] Re-run RGB/IR fusion with verified sequence-local GT before making a
      fusion claim.
