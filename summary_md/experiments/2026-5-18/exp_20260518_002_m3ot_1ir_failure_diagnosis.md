# exp_20260518_002_m3ot_1ir_failure_diagnosis

## Purpose

Diagnose why `1/ir` appeared to remain zero-TP after balanced M3OT fine-tuning
in `exp_20260518_001`.

## Hypothesis

The failure could be caused by one of four issues:

- the first 100 frames are not representative
- predictions are present but confidence is too low
- prediction boxes are spatially misaligned with GT
- the `1/ir` COCO GT used by previous evaluation is stale or mismatched

## Setup

- Fine-tuned weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Image stream: `data/M3OT/1/ir/val/1-08T/img1`
- MOT GT: `data/M3OT/1/ir/val/1-08T/gt/gt.txt`
- Original COCO GT: `data/M3OT/Annotations/1/ir/val_cocoformat.json`
- Device: Jetson `cuda:0`
- Frames: all `600`

## Code Change

Added:

```text
scripts/diagnose_m3ot_ir_predictions.py
scripts/build_m3ot_sequence_coco_from_mot.py
```

The first script runs low-threshold YOLO prediction, threshold sweeps, and
GT/prediction overlays. The second script converts a single MOT sequence
`gt.txt` into a sequence-local COCO JSON so the existing backend evaluation
script can be reused with the correct GT.

## Commands

Incorrect original-COCO n600 check:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/run_backend_review_experiment.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/backend_review_smoke/exp_20260518_002_m3ot_1_ir_val_n600_balanced_ft_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-coco data/M3OT/Annotations/1/ir/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 0 \
  --target-class-id 0 \
  --max-images 0 \
  --runs 1 \
  --skip-split
```

Low-threshold diagnostic:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/diagnose_m3ot_ir_predictions.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --gt data/M3OT/1/ir/val/1-08T/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_diagnosis/exp_20260518_002_1_ir_predictions \
  --device cuda:0 \
  --imgsz 640 \
  --class-id 0 \
  --max-frames 0 \
  --thresholds 0.001 0.003 0.005 0.01 0.03 0.05 0.10 0.25 \
  --predict-conf 0.001
```

Build sequence-local COCO GT:

```bash
python scripts/build_m3ot_sequence_coco_from_mot.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --gt data/M3OT/1/ir/val/1-08T/gt/gt.txt \
  --output outputs/m3ot_diagnosis/exp_20260518_002_1_ir_mot_gt_coco.json \
  --category-id 1 \
  --category-name vehicle
```

Correct MOT-derived COCO n600 check:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/run_backend_review_experiment.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/backend_review_smoke/exp_20260518_002_m3ot_1_ir_val_n600_balanced_ft_motgt_cuda \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-coco outputs/m3ot_diagnosis/exp_20260518_002_1_ir_mot_gt_coco.json \
  --gt-category-id 1 \
  --pred-class-id 0 \
  --target-class-id 0 \
  --max-images 0 \
  --runs 1 \
  --skip-split
```

## Output

```text
outputs/m3ot_diagnosis/exp_20260518_002_1_ir_predictions/
outputs/m3ot_diagnosis/exp_20260518_002_2_ir_predictions/
outputs/m3ot_diagnosis/exp_20260518_002_1_ir_mot_gt_coco.json
outputs/backend_review_smoke/exp_20260518_002_m3ot_1_ir_val_n600_balanced_ft_cuda/
outputs/backend_review_smoke/exp_20260518_002_m3ot_1_ir_val_n600_balanced_ft_motgt_cuda/
outputs/m3ot_diagnosis/exp_20260518_002_summary.csv
```

Overlay examples:

```text
outputs/m3ot_diagnosis/exp_20260518_002_1_ir_predictions/overlays/conf_0.01/
outputs/m3ot_diagnosis/exp_20260518_002_1_ir_predictions/overlays/conf_0.25/
```

## Key Findings

### GT mismatch

The original `1/ir` val COCO file does not match the evaluated sequence:

| Source | COCO Images | COCO Cat-1 Anns | MOT Boxes | First COCO File |
| --- | ---: | ---: | ---: | --- |
| `1/ir` | 600 | 21525 | 5602 | `.../val/1-09T/img1/000001.PNG` |
| `2/ir` | 600 | 7872 | 7872 | `.../val/2-08T/img1/000001.PNG` |

The current image stream is `1-08T`, but the original `1/ir` COCO val file
points to `1-09T`. This makes the previous zero-TP result invalid.

### Corrected n600 B0/B1 result

| Eval GT | Action | n_gt | TP | FP | FN | Precision | Recall | F1 | AP50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stale original COCO | B0 | 21525 | 4 | 5210 | 21521 | 0.000767 | 0.000186 | 0.000299 | 0.000000 |
| MOT-derived COCO | B0 | 5602 | 4206 | 1008 | 1396 | 0.806674 | 0.750803 | 0.777737 | 0.618772 |
| MOT-derived COCO | B1 | 5602 | 4206 | 1008 | 1396 | 0.806674 | 0.750803 | 0.777737 | 0.698480 |

### Threshold sweep using MOT GT

| Source | Threshold | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `1/ir` | 0.01 | 0.550845 | 0.913781 | 0.687345 |
| `1/ir` | 0.05 | 0.736193 | 0.851839 | 0.789805 |
| `1/ir` | 0.10 | 0.780078 | 0.820600 | 0.799826 |
| `1/ir` | 0.25 | 0.806439 | 0.751160 | 0.777819 |
| `2/ir` | 0.10 | 0.841340 | 0.874365 | 0.857534 |
| `2/ir` | 0.25 | 0.884428 | 0.805894 | 0.843337 |

## Interpretation

The `1/ir` detector did not actually fail after fine-tuning. The apparent
zero-TP result came from evaluating `1-08T` predictions against a stale COCO
annotation file for `1-09T`.

With sequence-local MOT-derived GT, `1/ir` is usable:

- B0 precision: `0.806674`
- B0 recall: `0.750803`
- B0 F1: `0.777737`

The best tested threshold for `1/ir` in the diagnostic sweep was around `0.10`
with F1 `0.799826`, suggesting source-specific confidence calibration can still
help.

## Decision

Correct the previous conclusion: `1/ir` is not a detector-domain failure after
balanced fine-tuning. It was a GT mismatch in the original COCO evaluation path.

Future M3OT IR evaluation should prefer sequence-local MOT-derived GT or a
verified COCO file. Do not use `data/M3OT/Annotations/1/ir/val_cocoformat.json`
for `data/M3OT/1/ir/val/1-08T/img1`.

## Next Actions

- [ ] Update the per-source fine-tune comparison in `exp_20260518_001` with the
      corrected `1/ir` result.
- [ ] Re-run `1/rgb`, `2/rgb`, and `2/ir` with verified sequence-local MOT
      COCO files for consistency.
- [ ] Then revisit same-source RGB/IR semantic fusion using verified GT and the
      fine-tuned checkpoint.
