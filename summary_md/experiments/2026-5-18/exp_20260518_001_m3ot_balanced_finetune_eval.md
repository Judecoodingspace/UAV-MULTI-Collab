# exp_20260518_001_m3ot_balanced_finetune_eval

## Purpose

Run a longer, balanced M3OT RGB/IR detector fine-tune after the one-epoch smoke,
then evaluate detection quality separately on `1/rgb`, `2/rgb`, `1/ir`, and
`2/ir`.

This experiment answers whether M3OT fine-tuning improves the detector enough
to revisit RGB/IR semantic fusion.

## Hypothesis

Balanced fine-tuning on real M3OT RGB/IR data should improve IR detector
quality, especially compared with the original VisDrone-style `weights/best.pt`
that failed badly on M3OT IR.

## Setup

- Device: Jetson Orin, `cuda:0`
- Start weights: `weights/best.pt`
- Fine-tuned weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Dataset base: `data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml`
- Balanced train subset:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/subset/`
- Train images: `4096`
- Val images: `800`
- Groups: `1_rgb`, `1_ir`, `2_rgb`, `2_ir`
- Class mapping: `vehicle -> 0`
- Epochs: `3`
- Batch: `4`
- Image size: `640`

Balanced subset:

| Split | `1_rgb` | `1_ir` | `2_rgb` | `2_ir` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1024 | 1024 | 1024 | 1024 | 4096 |
| val | 200 | 200 | 200 | 200 | 800 |

## Code Change

Added:

```text
scripts/build_m3ot_yolo_balanced_subset.py
```

The helper samples equal numbers of image paths from each M3OT source/modality
group and writes YOLO-compatible `train.txt`, `val.txt`, and dataset yaml files.

## Commands

Build balanced subset:

```bash
python scripts/build_m3ot_yolo_balanced_subset.py \
  --dataset-root data/m3ot_yolo_vehicle_mot \
  --output-dir outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/subset \
  --train-per-group 1024 \
  --val-per-group 200 \
  --seed 18
```

Fine-tune:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
yolo detect train \
  model=weights/best.pt \
  data=outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/subset/m3ot_vehicle_balanced.yaml \
  imgsz=640 epochs=3 batch=4 device=0 workers=0 \
  project=outputs/train_m3ot \
  name=exp_20260518_001_m3ot_balanced_finetune_eval \
  exist_ok=True plots=False val=True save=True verbose=True
```

Per-source evaluation used `scripts/run_backend_review_experiment.py` with:

```text
--weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt
--pred-class-id 0
--target-class-id 0
--gt-category-id 1
--max-images 100
--skip-split
```

## Output

Training output:

```text
outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/
```

Per-source detection outputs:

```text
outputs/backend_review_smoke/exp_20260518_001_m3ot_1_rgb_val_n100_balanced_ft_cuda/
outputs/backend_review_smoke/exp_20260518_001_m3ot_2_rgb_val_n100_balanced_ft_cuda/
outputs/backend_review_smoke/exp_20260518_001_m3ot_1_ir_val_n100_balanced_ft_cuda/
outputs/backend_review_smoke/exp_20260518_001_m3ot_2_ir_val_n100_balanced_ft_cuda/
```

Comparison CSV:

```text
outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/analysis/source_b0_b1_old_vs_balanced_ft.csv
```

## Training Metrics

Balanced 800-image val subset:

| Epoch | Train Box Loss | Train Cls Loss | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.54330 | 1.12558 | 0.79345 | 0.75403 | 0.76631 | 0.41949 |
| 2 | 1.42929 | 0.77366 | 0.82282 | 0.85934 | 0.83600 | 0.45087 |
| 3 | 1.35641 | 0.69723 | 0.82037 | 0.79260 | 0.80397 | 0.46328 |

Ultralytics final validation reported:

```text
all 800 images, 8814 instances, P=0.821, R=0.793, mAP50=0.804, mAP50-95=0.463
```

## Per-Source B0 Detection Metrics

All rows use the first 100 val frames and compare the original `weights/best.pt`
against the balanced fine-tuned checkpoint.

| Source | Precision Old | Precision New | Recall Old | Recall New | F1 Old | F1 New | TP Old -> New | FP Old -> New |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `1/rgb` | 0.911765 | 0.964072 | 0.885714 | 0.920000 | 0.898551 | 0.941520 | 465 -> 483 | 45 -> 18 |
| `2/rgb` | 0.642353 | 0.834586 | 0.734529 | 0.597309 | 0.685356 | 0.696289 | 819 -> 666 | 456 -> 132 |
| `1/ir` | 0.000000 | 0.806674* | 0.000000 | 0.750803* | 0.000000 | 0.777737* | 0 -> 4206* | 521 -> 1008* |
| `2/ir` | 0.400222 | 0.905405 | 0.321460 | 0.477293 | 0.356543 | 0.625073 | 361 -> 536 | 541 -> 56 |

## Interpretation

The answer is mixed:

- Fine-tuning clearly helps the aggregate balanced validation set.
- `2/ir` improves strongly in both precision and recall.
- `1/rgb` also improves in both precision and recall.
- `2/rgb` becomes much cleaner, but loses recall; F1 improves only slightly.
- The apparent `1/ir` zero-TP result was later diagnosed as a stale COCO GT
  mismatch; see `exp_20260518_002`.

Therefore, this experiment does not justify the statement that "IR training
made precision and recall clearly recover everywhere." It supports a narrower
claim: M3OT fine-tuning improves detector quality overall and makes IR usable,
but M3OT IR evaluation must use verified sequence-local GT. The starred
`1/ir` numbers above come from the corrected n600 MOT-derived GT evaluation in
`exp_20260518_002`, not from the original stale COCO n100 row.

## Decision

Accepted as a useful detector fine-tuning result, but not sufficient for
semantic-fusion claims.

Do not use stale `data/M3OT/Annotations/1/ir/val_cocoformat.json` for
`1-08T`. Re-run fusion/evaluation with verified sequence-local GT.

## Failed Attempts / Caveats

- This is still a subset fine-tune, not full M3OT training.
- Per-source evaluation uses first 100 val frames to stay comparable with
  previous M3OT smokes.
- The original per-source `1/ir` row used a stale COCO annotation file and is
  superseded by `exp_20260518_002`.

## Next Actions

- [x] Visualize fine-tuned `1/ir` predictions versus GT to check whether boxes
      are systematically shifted, scaled, or targeting background.
- [x] Evaluate `1/ir` over all 600 val frames to determine whether zero-TP is
      restricted to the first 100 frames.
- [ ] Re-run RGB/IR fusion with verified sequence-local GT.
