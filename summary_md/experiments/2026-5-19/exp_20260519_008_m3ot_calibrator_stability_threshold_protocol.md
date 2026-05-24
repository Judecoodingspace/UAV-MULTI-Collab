# exp_20260519_008_m3ot_calibrator_stability_threshold_protocol

## Purpose

Validate whether the learned promotion calibrator from `exp_20260519_007`
remains positive when its probability threshold is selected on a validation
split instead of swept directly on the formal test split.

This experiment intentionally does not introduce OSNet, sklearn, GBDT, or any
new embedding/model family. It tests threshold-selection stability only.

## Hypothesis

If the learned calibrator improvement is stable, then a calibrator trained on
frames `1-200` and threshold-selected on frames `201-300` should still beat B0
and Q/QM on held-out frames `301-600`.

## Setup

- Base source: `data/M3OT/1/rgb/val/1-08/img1`
- Support source: `data/M3OT/2/rgb/val/2-08/img1`
- Base GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Detector weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- ReID head:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Train frames: `1-200`
- Validation frames: `201-300`
- Test frames: `301-600`
- Device: Jetson `cuda:0`
- Calibrator: existing NumPy logistic model

## Code Change

Added:

```text
scripts/select_m3ot_calibrator_threshold.py
```

This helper reads a validation `reid_gated_fusion_summary.csv` and writes:

```text
selected_calibrator_threshold.json
```

Selection rule:

```text
candidate rows: *_CAL_LOGREG@p*
constraint: precision >= 0.745000
primary metric: max validation F1
tie-breakers: higher recall, lower mean_promoted_count, higher p
```

If no row satisfies the precision floor, the script selects the highest-F1 row
and records `constraint_satisfied=false`.

## Commands

Syntax check:

```bash
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_reid_gated_fusion.py scripts/select_m3ot_calibrator_threshold.py src/detection/yolo_reid.py
```

CPU smoke:

```text
outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_train_1_30/
outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_val_31_40/
outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_test_301_320/
```

Formal CUDA train:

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
  --output-dir outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda \
  --frame-start 1 \
  --frame-end 200 \
  --layer 15 \
  --roi-size 8 \
  --epochs 800 \
  --lr 0.05 \
  --l2 0.01 \
  --device cuda:0
```

Formal validation sweep:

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
  --output-dir outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda \
  --frame-start 201 \
  --frame-end 300 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 \
  --b2-reid-thresholds 0.65 \
  --enhanced-gates \
  --learned-calibrator-gates \
  --calibrator-checkpoint outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/calibrator_best.json \
  --calibrator-thresholds 0.30 0.40 0.50 0.60 0.70 0.80 \
  --device cuda:0
```

Threshold selection:

```bash
python scripts/select_m3ot_calibrator_threshold.py \
  --summary-csv outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/reid_gated_fusion_summary.csv \
  --output-json outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/selected_calibrator_threshold.json \
  --precision-floor 0.745000
```

Formal test with selected threshold:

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
  --output-dir outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 \
  --b2-reid-thresholds 0.65 \
  --enhanced-gates \
  --learned-calibrator-gates \
  --calibrator-checkpoint outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/calibrator_best.json \
  --calibrator-thresholds 0.50 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/
outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/
outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda/
```

Key files:

```text
calibrator_best.json
calibrator_training_summary.csv
reid_gated_fusion_summary.csv
reid_support_pairs.csv
selected_calibrator_threshold.json
```

## Training Summary

Formal training frames `1-200`:

```text
samples: 884
positive: 322
internal tail-validation best threshold: 0.40
internal tail-validation sample-level F1: 0.727273
```

## Validation Threshold Selection

Validation frames `201-300` selected:

```json
{
  "selected_action_id": "REID_B3_TUNED_CAL_LOGREG@p0.50",
  "selected_probability_threshold": 0.5,
  "constraint_satisfied": true,
  "precision_floor": 0.745,
  "selected_metrics": {
    "precision": 0.853516,
    "recall": 0.873127,
    "f1": 0.863210,
    "mean_promoted_count": 2.540000
  }
}
```

Validation key rows:

| Action | Precision | Recall | F1 | Mean Promoted |
| --- | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.876812 | 0.785714 | 0.828767 | 0.000000 |
| `REID_B3_TUNED_Q@0.65` | 0.876584 | 0.794705 | 0.833639 | 0.210000 |
| `REID_B3_TUNED_CAL_LOGREG@p0.50` | 0.853516 | 0.873127 | 0.863210 | 2.540000 |
| `REID_B2_RECALL_CAL_LOGREG@p0.50` | 0.849515 | 0.874126 | 0.861645 | 2.660000 |

## Test Metrics

Formal test frames `301-600`, using only validation-selected `p0.50`.

| Action | Precision | Recall | F1 | Mean Promoted | Delta F1 vs B0 | Delta F1 vs Q/QM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.000000 | 0.000000 | -0.000609 |
| `REID_B3_TUNED_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 | 0.000000 |
| `REID_B3_TUNED_CAL_LOGREG@p0.50` | 0.724972 | 0.873066 | 0.792157 | 0.510000 | -0.003239 | -0.003848 |
| `REID_B2_RECALL_CAL_LOGREG@p0.50` | 0.723684 | 0.875796 | 0.792507 | 0.553333 | -0.002889 | -0.003498 |

Test support-pair schema check:

```text
CAL support rows: 724
CAL rows with calibrator_probability: 724
CAL accepted rows: 319
```

## Decision Rule Result

Main pass failed:

```text
required: F1 >= 0.797000, recall >= 0.852000, precision >= 0.745000
best selected-p test row: F1 0.792507, recall 0.875796, precision 0.723684
```

Weak pass failed:

```text
required: F1 >= 0.796005, recall >= 0.852000, precision >= 0.743000
best selected-p test row: F1 0.792507, recall 0.875796, precision 0.723684
```

## Interpretation

This is a negative stability result for the current validation threshold
protocol. The validation-selected `p0.50` looked strong on frames `201-300`,
but transferred poorly to frames `301-600`: recall remained high, while
precision dropped enough to lose F1 versus B0 and Q/QM.

The result does not reject learned calibration. It shows that the current
threshold-selection rule is not robust across time segments. In hindsight,
`exp_20260519_007` likely benefited from choosing `p0.70` directly on the
formal test sweep.

## Decision

Do not freeze the learned calibrator as a stable baseline yet.

Keep learned promotion calibration as a promising direction, but require a
stronger threshold selection/calibration protocol before OSNet or a larger
embedding model is introduced.

## Failed Attempts / Caveats

- CPU smoke produced expected Jetson sandbox CUDA/EGL warnings.
- Formal train/validation/test used `cuda:0`.
- The selected validation threshold was `p0.50`, not the test-sweep `p0.70`
  from `exp_20260519_007`.
- Test failure mode is recall-forward over-promotion, not lack of recall.

## Next Actions

- [ ] Revise threshold selection to use a stricter precision floor or
      precision-first objective.
- [ ] Consider selecting threshold by expected promoted-count budget, since
      validation selected a high-promotion operating point.
- [ ] Add a small calibration set closer to test distribution or use rolling
      validation windows before adding OSNet/ResNet18.
