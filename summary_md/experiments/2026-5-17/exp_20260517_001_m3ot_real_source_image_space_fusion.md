# exp_20260517_001_m3ot_real_source_image_space_fusion

## Purpose

Test whether the existing B2_RECALL / B3_TUNED backend fusion can move from
virtual crop sources to true M3OT synchronized RGB sources by treating
`1/rgb` and `2/rgb` as separate `source_id` values.

## Hypothesis

If M3OT sources `1/rgb/val/1-08` and `2/rgb/val/2-08` are sufficiently aligned
in image space, then proposal-rich B2/B3 fusion should improve recall over the
base single-source B0. If image-space alignment is invalid, B2 should create
many false positives and B3_TUNED should either reject additions or show no
gain.

## Setup

- Device: Jetson CUDA `cuda:0`, run outside restricted Codex sandbox.
- Weights: `weights/best.pt`
- Weight class map: VisDrone-style; all-vehicle predictions evaluated with
  classes `3 4 5 8`.
- Dataset: M3OT RGB val
- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- GT A: `data/M3OT/Annotations/1/rgb/val_cocoformat.json`
- GT B: `data/M3OT/Annotations/2/rgb/val_cocoformat.json`
- GT category: `1` (`vehicle`)
- Max images: `100`
- Association: existing image-space B2/B3 rule, no geometric cross-view
  alignment.

Both source sequences report `seqLength=600`, `imWidth=640`, `imHeight=512`,
`frameRate=10`, so frames were aligned by filename.

## Code Change

Added:

```text
scripts/run_m3ot_real_source_smoke.py
```

The script:

- accepts repeatable `--source SOURCE_ID=IMAGE_DIR`
- aligns frames by filename
- runs YOLO once per source frame
- writes source-level `candidate_detail.csv`
- builds B0/B1 from the base source
- builds B2_RECALL/B3_TUNED from proposal rows across all real sources
- reuses existing backend fusion and scale-aware GT evaluation logic

## Commands

Base source `m3ot_1_rgb`:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_real_source_smoke.py \
  --source m3ot_1_rgb=data/M3OT/1/rgb/val/1-08/img1 \
  --source m3ot_2_rgb=data/M3OT/2/rgb/val/2-08/img1 \
  --base-source-id m3ot_1_rgb \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_real_source_1_2_rgb_val_n100_best_vehicle_cuda \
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
```

Base source `m3ot_2_rgb`:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_real_source_smoke.py \
  --source m3ot_2_rgb=data/M3OT/2/rgb/val/2-08/img1 \
  --source m3ot_1_rgb=data/M3OT/1/rgb/val/1-08/img1 \
  --base-source-id m3ot_2_rgb \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_real_source_2_1_rgb_val_n100_best_vehicle_cuda \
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
outputs/backend_review_smoke/m3ot_real_source_1_2_rgb_val_n20_best_vehicle_cuda/
outputs/backend_review_smoke/m3ot_real_source_1_2_rgb_val_n100_best_vehicle_cuda/
outputs/backend_review_smoke/m3ot_real_source_2_1_rgb_val_n100_best_vehicle_cuda/
```

Each output contains:

```text
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
cost_quality_summary.csv
task_winner_map.csv
```

## Key Metrics

### Base `m3ot_1_rgb`, n=100

| Action | F1 | Precision | Recall | Small Recall | FP | FN | Payload Bytes | Latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.898551 | 0.911765 | 0.885714 | 0.885714 | 45 | 60 | 702.330000 | 43.169737 |
| B1 | 0.898551 | 0.911765 | 0.885714 | 0.885714 | 45 | 60 | 868.720000 | 42.663388 |
| B2_RECALL | 0.403997 | 0.261677 | 0.885714 | 0.885714 | 1312 | 60 | 3937.230000 | 45.495335 |
| B3_TUNED | 0.898551 | 0.911765 | 0.885714 | 0.885714 | 45 | 60 | 3937.230000 | 45.889363 |

### Base `m3ot_2_rgb`, n=100

| Action | F1 | Precision | Recall | Small Recall | FP | FN | Payload Bytes | Latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.685356 | 0.642353 | 0.734529 | 0.734529 | 456 | 296 | 1631.380000 | 43.500851 |
| B1 | 0.685356 | 0.642353 | 0.734529 | 0.734529 | 456 | 296 | 3068.510000 | 43.112431 |
| B2_RECALL | 0.549793 | 0.447383 | 0.713004 | 0.713004 | 982 | 320 | 3937.230000 | 45.918408 |
| B3_TUNED | 0.685356 | 0.642353 | 0.734529 | 0.734529 | 456 | 296 | 3937.230000 | 46.230294 |

## Interpretation

The real-source adapter works, and `weights/best.pt` is usable on M3OT RGB.
However, direct image-space fusion across M3OT source `1` and source `2` is not
valid as a semantic fusion claim:

- B2_RECALL does not improve recall for base source `1`; it preserves recall
  but increases FP from `45` to `1312`.
- B2_RECALL also hurts source `2`, reducing recall and F1 while increasing FP.
- B3_TUNED remains safe because it rejects additions, but that means it gives
  no quality gain over B0.

This supports the failure branch of the design brief: true cross-source M3OT
fusion should not use raw image-plane IoU/center association unless the sources
are first geometrically aligned.

## Failed Attempts / Caveats

- CUDA runs must be outside the restricted Codex sandbox; otherwise Jetson GPU
  device nodes are hidden.
- This experiment uses COCO GT from the same base source being evaluated.
- The second source is included as proposal evidence, but its boxes are not
  transformed into the base source coordinate frame.
- Therefore the current negative result is best interpreted as a coordinate
  alignment failure, not as evidence that real multi-source fusion is useless.

## Decision

Accept the adapter as a useful smoke tool. Reject direct image-space cross-view
association for M3OT `1/rgb` + `2/rgb` as a valid final fusion method.

## Next Actions

- [ ] Inspect M3OT metadata/paper for camera geometry, calibration, or intended
      multi-view association protocol.
- [ ] Test same-source RGB/IR pairing if the RGB and IR streams share an image
      plane more closely than source `1` vs source `2`.
- [ ] Add a geometry-aware association layer before claiming true multi-UAV
      cross-view semantic fusion.
