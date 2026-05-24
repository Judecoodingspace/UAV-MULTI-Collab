# exp_20260517_003_m3ot_rgb_ir_alignment_and_fusion

## Purpose

Check whether M3OT same-platform RGB/IR pairs are more suitable than cross-UAV
RGB/RGB pairs for image-space semantic fusion, and whether the current
B2_RECALL / B3_TUNED rules can already produce useful RGB/IR fusion gains.

## Hypothesis

RGB/IR streams from the same M3OT source should share more same-target image
space overlap than `1/rgb` versus `2/rgb`. If alignment is sufficiently good
and `weights/best.pt` produces useful IR proposals, RGB/IR B2/B3 fusion should
improve recall with less false-positive pressure than cross-UAV RGB/RGB.

## Setup

- Device for fusion smoke: Jetson CUDA `cuda:0`, outside restricted Codex
  sandbox.
- Weights: `weights/best.pt`
- Prediction classes: `3 4 5 8` as all-vehicle.
- GT category: M3OT `vehicle`, category/class `1`.
- Frames: first `100` frames for fusion smoke.
- Association: existing image-space rule:
  - IoU `>= 0.30`, or
  - center distance `<= 0.30 * mean bbox diagonal`

## Commands

Alignment diagnostics:

```bash
python scripts/analyze_m3ot_source_alignment.py \
  --source-a-id m3ot_1_rgb \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_1_ir \
  --source-b-gt data/M3OT/1/ir/val/1-08T/gt/gt.txt \
  --output-dir outputs/m3ot_alignment/exp_20260517_003_1_rgb_ir_gt_alignment \
  --iou-thres 0.30 \
  --center-dist-diag-factor 0.30

python scripts/analyze_m3ot_source_alignment.py \
  --source-a-id m3ot_2_rgb \
  --source-a-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --source-b-id m3ot_2_ir \
  --source-b-gt data/M3OT/2/ir/val/2-08T/gt/gt.txt \
  --output-dir outputs/m3ot_alignment/exp_20260517_003_2_rgb_ir_gt_alignment \
  --iou-thres 0.30 \
  --center-dist-diag-factor 0.30
```

RGB/IR fusion smokes:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_real_source_smoke.py \
  --source m3ot_1_rgb=data/M3OT/1/rgb/val/1-08/img1 \
  --source m3ot_1_ir=data/M3OT/1/ir/val/1-08T/img1 \
  --base-source-id m3ot_1_rgb \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_real_source_1_rgb_ir_val_n100_best_vehicle_cuda \
  --device cuda:0 \
  --gt-coco data/M3OT/Annotations/1/rgb/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
  --runs 1 \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --augment-conflict-iou-thres 0.40

env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_real_source_smoke.py \
  --source m3ot_2_rgb=data/M3OT/2/rgb/val/2-08/img1 \
  --source m3ot_2_ir=data/M3OT/2/ir/val/2-08T/img1 \
  --base-source-id m3ot_2_rgb \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_real_source_2_rgb_ir_val_n100_best_vehicle_cuda \
  --device cuda:0 \
  --gt-coco data/M3OT/Annotations/2/rgb/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
  --runs 1 \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --augment-conflict-iou-thres 0.40
```

## Output

```text
outputs/m3ot_alignment/exp_20260517_003_1_rgb_ir_gt_alignment/
outputs/m3ot_alignment/exp_20260517_003_2_rgb_ir_gt_alignment/
outputs/backend_review_smoke/m3ot_real_source_1_rgb_ir_val_n100_best_vehicle_cuda/
outputs/backend_review_smoke/m3ot_real_source_2_rgb_ir_val_n100_best_vehicle_cuda/
```

## Alignment Metrics

| Pair | Shared Pairs | IoU p50 | IoU p90 | Norm Center Dist p50 | Current Rule Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1/rgb` vs `1/ir` | 5402 | 0.203581 | 0.544555 | 0.419871 | 0.394669 |
| `2/rgb` vs `2/ir` | 7618 | 0.083880 | 0.406078 | 0.609048 | 0.199921 |
| `1/rgb` vs `2/rgb` reference | 4530 | 0.000000 | 0.000000 | 11.347428 | 0.000000 |

RGB/IR is much better aligned than cross-UAV RGB/RGB, but the current
image-space rule still misses most same-target GT pairs.

## Fusion Metrics

### Base `1/rgb`, n=100

| Action | F1 | Precision | Recall | TP | FP | FN | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.898551 | 0.911765 | 0.885714 | 465 | 45 | 60 | 702.330000 |
| B1 | 0.898551 | 0.911765 | 0.885714 | 465 | 45 | 60 | 868.720000 |
| B2_RECALL | 0.691176 | 0.562874 | 0.895238 | 470 | 365 | 55 | 2395.670000 |
| B3_TUNED | 0.898551 | 0.911765 | 0.885714 | 465 | 45 | 60 | 2395.670000 |

### Base `2/rgb`, n=100

| Action | F1 | Precision | Recall | TP | FP | FN | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.685356 | 0.642353 | 0.734529 | 819 | 456 | 296 | 1631.380000 |
| B1 | 0.685356 | 0.642353 | 0.734529 | 819 | 456 | 296 | 3068.510000 |
| B2_RECALL | 0.486016 | 0.371850 | 0.701345 | 782 | 1321 | 333 | 6188.430000 |
| B3_TUNED | 0.684211 | 0.640344 | 0.734529 | 819 | 460 | 296 | 6188.430000 |

## Interpretation

RGB/IR is a more promising real-data direction than `1/rgb` versus `2/rgb`,
because same-source RGB/IR has many shared targets and nonzero image-space
overlap. However, the current B2/B3 rules still do not produce a useful
semantic-fusion result:

- For source `1`, B2_RECALL adds only `+5` TP and reduces FN by `5`, but adds
  `+320` FP. F1 drops from `0.898551` to `0.691176`.
- For source `2`, B2_RECALL reduces both precision and recall.
- B3_TUNED remains safe for source `1` but adds no gain; for source `2` it adds
  a few FP with no recall gain.

The likely bottlenecks are:

- RGB/IR is only partially image-aligned, not perfectly aligned.
- `weights/best.pt` was trained on RGB-style VisDrone imagery, so IR proposal
  quality may be weak or poorly calibrated.
- The current `review_multi_source_score_thres=0.80` and image-space
  association thresholds were tuned for virtual RGB views, not RGB/IR.

## Decision

Do not claim current B2/B3 works on M3OT RGB/IR. Keep RGB/IR as a more
promising real-data path than cross-UAV RGB/RGB, but it needs either
RGB/IR-specific calibration, modality-aware confidence handling, or
alignment-aware association.

## Next Actions

- [ ] Inspect IR-only B0/B1 quality with IR GT to quantify whether
      `weights/best.pt` produces useful IR detections.
- [ ] Run an RGB/IR threshold sweep with stricter multi-source acceptance and
      possibly source-specific score weights.
- [ ] Consider training or fine-tuning a M3OT RGB/IR vehicle detector before
      using IR proposals as fusion evidence.
