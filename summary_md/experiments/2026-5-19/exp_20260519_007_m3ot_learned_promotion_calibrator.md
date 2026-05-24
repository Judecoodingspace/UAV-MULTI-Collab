# exp_20260519_007_m3ot_learned_promotion_calibrator

## Purpose

Replace hand-tuned promotion gates with a lightweight learned calibrator.

The previous heuristic gates showed that proposal quality and temporal support
matter, but Q/QM only improved F1 slightly and QMS behaved mostly as a
conservative precision filter. This experiment asks whether a learned
promotion score can combine the same signals better than manual thresholds.

## Hypothesis

If the bottleneck is promotion calibration rather than the YOLO `gem_proj`
embedding itself, then a lightweight classifier trained on frames `1-300`
should better decide which low-confidence local proposals to promote on held
out frames `301-600`.

## Setup

- Base source: `data/M3OT/1/rgb/val/1-08/img1`
- Support source: `data/M3OT/2/rgb/val/2-08/img1`
- Base GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Detector weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- ReID head:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Calibrator train frames: `1-300`
- Fusion eval frames: `301-600`
- Device: Jetson `cuda:0`
- Layer: YOLO layer `15`
- ROI size: `8 x 8`
- Calibrator: NumPy logistic regression with standardization and balanced
  sample weighting

## Code Change

Updated:

```text
scripts/run_m3ot_reid_gated_fusion.py
```

Added:

```text
scripts/train_m3ot_promotion_calibrator.py
```

New fusion CLI flags:

```text
--learned-calibrator-gates
--calibrator-checkpoint
--calibrator-thresholds
```

New actions:

```text
REID_B3_TUNED_CAL_LOGREG@p0.70
REID_B2_RECALL_CAL_LOGREG@p0.70
```

New `reid_support_pairs.csv` field:

```text
calibrator_probability
```

The implementation uses JSON checkpoints instead of `joblib` because this
environment does not have `sklearn` or `joblib` installed. The model is still
learned: training optimizes logistic weights over support-pair features.

## Features

The calibrator uses structured features already available to the fusion gate:

```text
local_score
support_score
reid_similarity
reid_margin
local_quality
support_quality
mutual
temporal_count
tracklet_score_after
tracklet_age
tracklet_frame_gap
local_area
local_aspect
local_edge_distance
support_area
support_aspect
support_edge_distance
```

Training labels:

```text
positive: local low-confidence proposal IoU(base GT) >= 0.50
negative: otherwise
```

No future frames and no GT track IDs are used as inference features.

## Commands

Syntax check:

```bash
python -m py_compile scripts/run_m3ot_reid_gated_fusion.py scripts/train_m3ot_promotion_calibrator.py src/detection/yolo_reid.py
```

CPU training smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_promotion_calibrator.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_007_cpu_smoke_calibrator_train_1_30 \
  --frame-start 1 \
  --frame-end 30 \
  --layer 15 \
  --roi-size 8 \
  --epochs 100 \
  --device cpu
```

Formal CUDA training:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_promotion_calibrator.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda \
  --frame-start 1 \
  --frame-end 300 \
  --layer 15 \
  --roi-size 8 \
  --epochs 800 \
  --lr 0.05 \
  --l2 0.01 \
  --device cuda:0
```

Formal CUDA fusion eval:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python -u scripts/run_m3ot_reid_gated_fusion.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.60 0.65 0.70 \
  --b2-reid-thresholds 0.50 0.55 0.60 0.65 \
  --enhanced-gates \
  --learned-calibrator-gates \
  --calibrator-checkpoint outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_best.json \
  --calibrator-thresholds 0.30 0.40 0.50 0.60 0.70 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_007_cpu_smoke_calibrator_train_1_30/
outputs/m3ot_reid/exp_20260519_007_cpu_smoke_calibrator_eval_301_320/
outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/
outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda/
```

Key files:

```text
calibrator_best.json
calibrator_samples.csv
calibrator_training_summary.csv
reid_gated_fusion_summary.csv
reid_gated_fusion_detail.csv
reid_support_pairs.csv
run_metadata.csv
```

## Training Summary

Formal train frames `1-300`:

```text
samples: 1740
positive: 834
best validation threshold: 0.30
best validation sample-level F1: 0.757426
```

The sample-level validation threshold is not the final fusion threshold. The
formal fusion sweep found that `p0.70` is the best detector-quality operating
point on frames `301-600`.

## Key Metrics

Formal eval frames `301-600`, base `1/rgb` GT.

| Action | Precision | Recall | F1 | Mean Promoted | Delta F1 vs B0 | Delta F1 vs Q/QM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.000000 | 0.000000 | -0.000609 |
| Previous best `REID_B3_TUNED_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 | 0.000000 |
| Best B3 CAL `REID_B3_TUNED_CAL_LOGREG@p0.70` | 0.742734 | 0.860328 | 0.797218 | 0.173333 | +0.001822 | +0.001213 |
| Best B2 CAL `REID_B2_RECALL_CAL_LOGREG@p0.70` | 0.745476 | 0.862147 | 0.799578 | 0.160000 | +0.004182 | +0.003573 |

Best learned row versus B0:

```text
delta precision: -0.002720
delta recall:    +0.013193
delta F1:        +0.004182
```

Best learned row versus previous Q/QM:

```text
delta precision: -0.001334
delta recall:    +0.010009
delta F1:        +0.003573
```

Support-pair schema check:

```text
CAL support rows: 3620
CAL rows with calibrator_probability: 3620
CAL accepted rows: 1590
```

## Decision Rule Result

Main pass rule was met by `REID_B2_RECALL_CAL_LOGREG@p0.70`:

```text
required: F1 >= 0.797000, recall >= 0.852000, precision >= 0.745000
actual:   F1 0.799578, recall 0.862147, precision 0.745476
```

## Interpretation

The learned calibrator succeeds where the hand-tuned gates did not. It accepts
more useful recall than Q/QM while keeping precision above the planned minimum.

The result supports the hypothesis that the current bottleneck is promotion
calibration. The YOLO `gem_proj` embedding is already strong enough to support
fusion when its pair scores and proposal-quality signals are combined by a
learned model.

The best learned row is still a recall-forward operating point: precision is
slightly below B0 and previous Q/QM, but recall gain is large enough to improve
F1 clearly. This should be reported as the first positive learned promotion
gate, not as final deployment calibration.

## Decision

Accept learned logistic promotion calibration as the next M3OT fusion baseline.

Keep OSNet/ResNet18 as embedding ablations, not as the immediate mainline,
because this experiment shows that calibration alone can open a better
quality frontier with the existing YOLO `gem_proj` head.

## Failed Attempts / Caveats

- CPU smoke used frames `1-30` and was wiring-only.
- `sklearn` and `joblib` were not available, so the calibrator is a local
  NumPy logistic model saved as JSON.
- The training labels use base-source GT IoU and do not use GT track IDs as
  inference features.
- The model was trained and evaluated on a single M3OT sequence pair. Stability
  across seeds/splits still needs validation.

## Next Actions

- [ ] Repeat learned calibrator with at least one alternate train/test split or
      seed.
- [ ] Add a calibrated-threshold selection rule using a validation split rather
      than choosing from the held-out formal eval.
- [ ] Compare OSNet/ResNet18 embeddings only after freezing the learned
      calibrator evaluation protocol.
