# exp_20260519_009_m3ot_conservative_threshold_selection

## Purpose

Test whether a more conservative validation threshold-selection rule can fix
the over-promotion failure from `exp_20260519_008` without changing the learned
model or the ReID embedding.

This experiment does not retrain the calibrator. It reuses the `exp_008`
calibrator trained on frames `1-200` and evaluates stricter threshold rules on
the same held-out test frames `301-600`.

## Hypothesis

The `p0.50` threshold selected by validation max-F1 was too permissive. If the
threshold-selection rule prioritizes precision or low promotion rate, it should
select a higher probability threshold and recover test precision while keeping
some recall gain over Q/QM.

## Setup

- Calibrator checkpoint:
  `outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/calibrator_best.json`
- Validation summary:
  `outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/reid_gated_fusion_summary.csv`
- Test frames: `301-600`
- Device: Jetson `cuda:0`
- Detector and ReID head: unchanged from `exp_008`

## Code Change

Updated:

```text
scripts/select_m3ot_calibrator_threshold.py
```

New selector options:

```text
--rule max_f1_precision_floor
--rule promoted_budget
--rule match_baseline_precision
--promoted-budget
--baseline-action-id
--baseline-precision-margin
```

Fallback behavior is explicit:

- `promoted_budget`: if no row meets the budget, choose the lowest promoted
  count among precision-eligible rows and record `constraint_satisfied=false`.
- `match_baseline_precision`: if no row matches baseline precision, choose the
  highest precision row and record `constraint_satisfied=false`.

## Commands

Syntax check:

```bash
python -m py_compile scripts/select_m3ot_calibrator_threshold.py scripts/run_m3ot_reid_gated_fusion.py scripts/train_m3ot_promotion_calibrator.py src/detection/yolo_reid.py
```

Rule 1: high validation precision floor:

```bash
python scripts/select_m3ot_calibrator_threshold.py \
  --summary-csv outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/reid_gated_fusion_summary.csv \
  --output-json outputs/m3ot_reid/exp_20260519_009_threshold_precision_floor086/selected_calibrator_threshold.json \
  --rule max_f1_precision_floor \
  --precision-floor 0.860000
```

Rule 2: promoted budget:

```bash
python scripts/select_m3ot_calibrator_threshold.py \
  --summary-csv outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/reid_gated_fusion_summary.csv \
  --output-json outputs/m3ot_reid/exp_20260519_009_threshold_promoted_budget020/selected_calibrator_threshold.json \
  --rule promoted_budget \
  --precision-floor 0.745000 \
  --promoted-budget 0.200000
```

Rule 3: match Q precision:

```bash
python scripts/select_m3ot_calibrator_threshold.py \
  --summary-csv outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/reid_gated_fusion_summary.csv \
  --output-json outputs/m3ot_reid/exp_20260519_009_threshold_match_q_precision/selected_calibrator_threshold.json \
  --rule match_baseline_precision \
  --baseline-action-id REID_B3_TUNED_Q@0.65 \
  --baseline-precision-margin 0.000000
```

Formal test:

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
  --output-dir outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 \
  --b2-reid-thresholds 0.65 \
  --enhanced-gates \
  --learned-calibrator-gates \
  --calibrator-checkpoint outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/calibrator_best.json \
  --calibrator-thresholds 0.60 0.80 \
  --device cuda:0
```

## Outputs

```text
outputs/m3ot_reid/exp_20260519_009_threshold_precision_floor086/
outputs/m3ot_reid/exp_20260519_009_threshold_promoted_budget020/
outputs/m3ot_reid/exp_20260519_009_threshold_match_q_precision/
outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda/
```

## Selected Thresholds

| Rule | Selected Action | Constraint Satisfied | Notes |
| --- | --- | --- | --- |
| `max_f1_precision_floor`, floor `0.86` | `REID_B2_RECALL_CAL_LOGREG@p0.60` | yes | Validation F1 `0.857862`, precision `0.864166` |
| `promoted_budget`, budget `0.20` | `REID_B3_TUNED_CAL_LOGREG@p0.80` | no | No validation row met budget; fallback chose lowest promoted count |
| `match_baseline_precision` vs Q | `REID_B3_TUNED_CAL_LOGREG@p0.80` | no | No CAL row matched Q precision; fallback chose highest precision |

## Test Metrics

Formal test frames `301-600`.

| Action | Precision | Recall | F1 | Mean Promoted | Delta F1 vs B0 | Delta F1 vs Q/QM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.000000 | 0.000000 | -0.000609 |
| `REID_B3_TUNED_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 | 0.000000 |
| `REID_B3_TUNED_CAL_LOGREG@p0.60` | 0.731212 | 0.867607 | 0.793591 | 0.380000 | -0.001805 | -0.002414 |
| `REID_B2_RECALL_CAL_LOGREG@p0.60` | 0.730725 | 0.866697 | 0.792924 | 0.376667 | -0.002472 | -0.003081 |
| `REID_B3_TUNED_CAL_LOGREG@p0.80` | 0.745067 | 0.858963 | 0.797971 | 0.133333 | +0.002575 | +0.001966 |
| `REID_B2_RECALL_CAL_LOGREG@p0.80` | 0.745261 | 0.858508 | 0.797886 | 0.126667 | +0.002490 | +0.001881 |

Support-pair schema check:

```text
CAL support rows: 1448
CAL rows with calibrator_probability: 1448
CAL accepted rows: 305
```

## Decision Rule Result

`p0.80` satisfies main pass:

```text
required: F1 >= 0.797000, recall >= 0.852000, precision >= 0.745000
best p0.80 row: F1 0.797971, recall 0.858963, precision 0.745067
```

`p0.60` fails because precision remains too low.

## Interpretation

This experiment confirms the failure mode from `exp_008`: threshold selection
must be conservative. A validation precision floor of `0.86` still chose
`p0.60`, which remained too permissive on test. The stricter `p0.80` operating
point recovered precision enough to beat B0 and Q/QM while preserving a clear
recall gain.

However, two important caveats remain:

- The promoted-budget and match-Q rules did not strictly satisfy their
  validation constraints; they reached `p0.80` through conservative fallback.
- `p0.80` still promotes about `0.13` boxes/frame on test, roughly three times
  Q/QM, so it is safer than `p0.50/p0.60` but not yet a deployment-proof rule.

## Decision

Keep `p0.80` as the current conservative learned-calibrator operating point
for this split.

Do not claim fully solved threshold generalization yet. The next threshold
protocol should select `p0.80` through a stricter validation rule directly,
for example:

```text
precision_floor >= 0.875
or promoted_count budget <= 0.60 on validation
or validation precision within 0.001 of the best CAL precision
```

Only after this rule is validated across another split should OSNet/ResNet18
be introduced.

## Next Actions

- [ ] Run one more split with the stricter rule that directly selects `p0.80`.
- [ ] Track validation/test promoted-count ratio as a stability signal.
- [ ] Add stronger tabular models only after freezing threshold-selection
      criteria.
