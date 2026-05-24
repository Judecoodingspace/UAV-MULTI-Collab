# exp_20260517_004_m3ot_ir_only_detection

## Purpose

Determine whether `weights/best.pt` provides usable M3OT IR detections before
spending effort on RGB/IR fusion sweeps.

## Hypothesis

The poor RGB/IR fusion result in `exp_20260517_003` may be caused by weak or
miscalibrated IR proposals. If IR-only B0/B1 quality is low, current
`best.pt` should not be used as a trusted IR proposal source for semantic
fusion.

## Setup

- Device: Jetson CUDA `cuda:0`, run outside restricted Codex sandbox.
- Weights: `weights/best.pt`
- Dataset: M3OT IR val
- Source 1: `data/M3OT/1/ir/val/1-08T/img1`
- Source 2: `data/M3OT/2/ir/val/2-08T/img1`
- GT 1: `data/M3OT/Annotations/1/ir/val_cocoformat.json`
- GT 2: `data/M3OT/Annotations/2/ir/val_cocoformat.json`
- GT category: `1` (`vehicle`)
- Prediction classes: `3 4 5 8`
- Max images: `100`
- Split features: skipped

## Commands

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_1_ir_val_n100_best_vehicle_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-coco data/M3OT/Annotations/1/ir/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
  --runs 1 \
  --skip-split \
  --use-b2-recall-action-id \
  --use-b3-tuned-action-id \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --augment-conflict-iou-thres 0.40

env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/M3OT/2/ir/val/2-08T/img1 \
  --weights weights/best.pt \
  --output-dir outputs/backend_review_smoke/m3ot_2_ir_val_n100_best_vehicle_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-coco data/M3OT/Annotations/2/ir/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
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

## Output

```text
outputs/backend_review_smoke/m3ot_1_ir_val_n100_best_vehicle_cuda/
outputs/backend_review_smoke/m3ot_2_ir_val_n100_best_vehicle_cuda/
```

## Key Metrics

### Source `1/ir`, n=100

| Action | F1 | Precision | Recall | TP | FP | FN | Mean Det |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.000000 | 0.000000 | 0.000000 | 0 | 521 | 4269 | 5.210000 |
| B1 | 0.000000 | 0.000000 | 0.000000 | 0 | 521 | 4269 | 12.130000 |
| B2_RECALL | 0.000745 | 0.001818 | 0.000468 | 2 | 1098 | 4267 | 11.000000 |
| B3_TUNED | 0.000000 | 0.000000 | 0.000000 | 0 | 599 | 4269 | 5.990000 |

### Source `2/ir`, n=100

| Action | F1 | Precision | Recall | TP | FP | FN | Mean Det |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.356543 | 0.400222 | 0.321460 | 361 | 541 | 762 | 9.020000 |
| B1 | 0.356543 | 0.400222 | 0.321460 | 361 | 541 | 762 | 25.250000 |
| B2_RECALL | 0.308680 | 0.248640 | 0.406946 | 457 | 1381 | 666 | 18.380000 |
| B3_TUNED | 0.361823 | 0.387589 | 0.339270 | 381 | 602 | 742 | 9.830000 |

## Interpretation

`weights/best.pt` is not a reliable IR detector for M3OT:

- On `1/ir`, B0/B1 produce zero true positives against the IR GT. B2 recovers
  only `2` TP while adding `1098` FP.
- On `2/ir`, B0 detects some vehicles, but quality is much weaker than RGB.
  B2 improves recall from `0.321460` to `0.406946`, but FP increases from `541`
  to `1381` and F1 drops. B3_TUNED gives a tiny F1 improvement over B0, but the
  result is not strong enough for a positive fusion claim.

This explains the RGB/IR fusion failure in `exp_20260517_003`: IR proposals are
not a trustworthy source under the current RGB-trained VisDrone checkpoint and
untuned metadata fusion thresholds.

## Decision

Do not run a large RGB/IR fusion sweep with the current `weights/best.pt` as if
IR proposals are reliable. First improve or calibrate the IR detector/source.

Recommended next step: train or fine-tune an M3OT RGB/IR vehicle detector, or
run a small source-reliability experiment that downweights/filters IR proposals
very aggressively.

## Failed Attempts / Caveats

- CUDA had to run outside the restricted Codex sandbox.
- This experiment evaluates only the first 100 frames of the val sequences.
- The huge difference between `1/ir` and `2/ir` suggests either strong source
  domain variation or checkpoint/class calibration mismatch for IR.

## Next Actions

- [ ] Inspect M3OT label/image samples for `1/ir` to confirm the GT/image
      pairing and visual domain.
- [ ] Consider fine-tuning a detector on M3OT RGB/IR vehicle labels.
- [ ] If fusion is still desired before fine-tuning, test source-specific IR
      score weighting or high IR proposal thresholds as a diagnostic only.
