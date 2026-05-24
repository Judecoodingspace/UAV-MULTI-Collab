# exp_20260520_002_labeled_candidates_301_600

## Purpose

Generate label-bearing M3OT candidate samples for frames `301-600` so the
budgeted promotion protocol can be validated beyond the original `1-300`
training/calibration sample file.

The previous offline budget experiment could not test `301-600` at candidate
level because `reid_support_pairs.csv` records support pairs and accepted flags
but not ground-truth candidate labels.

## Hypothesis

The existing candidate sampling path can be reused to emit `calibrator_samples`
for held-out frames without retraining the logistic calibrator.

## Setup

- Base source: `data/M3OT/1/rgb/val/1-08/img1`
- Support source: `data/M3OT/2/rgb/val/2-08/img1`
- Base GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Detector weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- ReID head:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Frames: `301-600`
- Device: Jetson `cuda:0`
- Candidate label: local low-confidence proposal IoU with base GT `>= 0.50`

## Code Change

Updated:

```text
scripts/train_m3ot_promotion_calibrator.py
```

New flag:

```text
--samples-only
```

When set, the script writes `calibrator_samples.csv` and `run_metadata.json`
then skips logistic training and checkpoint writing. The default training
behavior remains unchanged.

## Commands

Syntax check:

```bash
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_budget_calibration_experiment.py
```

CPU smoke:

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
  --output-dir outputs/m3ot_reid/exp_20260520_002_smoke_labeled_candidates_301_310 \
  --frame-start 301 \
  --frame-end 310 \
  --layer 15 \
  --roi-size 8 \
  --samples-only \
  --device cpu
```

Formal CUDA sample generation:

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
  --output-dir outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --samples-only \
  --device cuda:0
```

The formal CUDA command required execution outside the restricted sandbox
because the sandbox hid Jetson GPU device nodes.

## Output

```text
outputs/m3ot_reid/exp_20260520_002_smoke_labeled_candidates_301_310/
outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/
```

Key files:

```text
calibrator_samples.csv
run_metadata.json
```

## Key Metrics

| Run | Frames | Samples | Positive | Negative | Device |
| --- | --- | ---: | ---: | ---: | --- |
| smoke | 301-310 | 72 | 18 | 54 | CPU |
| formal | 301-600 | 724 | 210 | 514 | `cuda:0` |

## Interpretation

The candidate-label generation path works for the held-out frame range and
produces both positive and negative samples. This closes the main data gap from
`exp_20260520_001`.

## Decision

Accept the labeled `301-600` candidate sample file for the next offline budget
protocol experiment.

## Failed Attempts / Caveats

- Running the formal CUDA command inside the default sandbox failed with
  `NvRmMemInitNvmap failed`; rerunning with escalated execution succeeded.
- CPU smoke is only a wiring check, not a formal timing result.

## Next Actions

- [x] Feed the `301-600` samples into the multi-block conservative budget
      selection protocol.
