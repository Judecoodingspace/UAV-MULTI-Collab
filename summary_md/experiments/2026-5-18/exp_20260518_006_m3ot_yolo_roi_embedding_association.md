# exp_20260518_006_m3ot_yolo_roi_embedding_association

## Purpose

Test whether YOLO intermediate-layer ROI pooled embeddings provide a stronger
cross-UAV association signal than the handcrafted RGB/HSV/edge histograms from
`exp_20260518_004/005`.

This is still an offline association diagnostic. GT track IDs are used only to
label positive/negative pairs and compute Top-k hits.

## Hypothesis

YOLO intermediate features should encode vehicle shape and semantic structure
better than color/edge histograms. Therefore ROI pooled embeddings from layers
`15/18/21` may improve Top-k cross-source matching for M3OT `1/rgb` and
`2/rgb`.

## Setup

- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Device:
  - n5 wiring smoke: CPU
  - n100 and n600: Jetson `cuda:0`
- Layers: `15`, `18`, `21`, plus `concat`
- ROI pooling: map GT bbox to feature map, concatenate channel mean and max
  pooled vectors, L2 normalize
- Metrics: AUC, Top-1/3/5 accuracy, MRR, random Top-k baseline, lift vs random

## Code Change

Added:

```text
scripts/diagnose_m3ot_yolo_roi_association.py
```

The script uses the existing `YoloSplitExecutor` module-by-module forward path
to extract layer outputs and ROI pool GT boxes from the selected layers.

## Commands

Syntax check:

```bash
python -m py_compile scripts/diagnose_m3ot_yolo_roi_association.py
```

CPU n5 wiring smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/diagnose_m3ot_yolo_roi_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_cpu_smoke_n5 \
  --frame-start 1 \
  --frame-end 5 \
  --layers 15 18 21 \
  --top-k 1 3 5 \
  --device cpu
```

n100 CUDA smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/diagnose_m3ot_yolo_roi_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_n100 \
  --frame-start 1 \
  --frame-end 100 \
  --layers 15 18 21 \
  --top-k 1 3 5 \
  --device cuda:0
```

n600 CUDA full:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/diagnose_m3ot_yolo_roi_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_n600 \
  --frame-start 1 \
  --frame-end 600 \
  --layers 15 18 21 \
  --top-k 1 3 5 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_cpu_smoke_n5/
outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_n100/
outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_n600/
```

Key files:

```text
roi_summary.csv
roi_topk_summary.csv
roi_rank_detail.csv
roi_pair_scores.csv
roi_pair_scores_sample.csv
```

## Key Metrics

### n100

| Feature | AUC | Top-1 | Top-3 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| l15 | 0.830598 | 0.496842 | 0.802105 | 0.901053 | 0.664238 |
| l18 | 0.524404 | 0.162105 | 0.421053 | 0.600000 | 0.356511 |
| l21 | 0.492541 | 0.168421 | 0.385263 | 0.538947 | 0.338886 |
| concat | 0.579028 | 0.187368 | 0.448421 | 0.574737 | 0.370695 |

### n600

| Feature | AUC | Top-1 | Top-3 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| l15 | 0.629867 | 0.184989 | 0.395806 | 0.520751 | 0.348036 |
| l18 | 0.524979 | 0.105740 | 0.253642 | 0.381457 | 0.254745 |
| l21 | 0.527834 | 0.105740 | 0.272406 | 0.398013 | 0.259975 |
| concat | 0.552899 | 0.116998 | 0.290287 | 0.424945 | 0.273196 |

## Interpretation

The YOLO ROI embedding hypothesis is rejected for this simple pooling setup.

Layer `15` is the only useful layer and is strong on the first 100 frames, but
it does not generalize to the full sequence. On n600, `l15` Top-5 is only
`0.520751`, below both the planned `0.80` threshold and the handcrafted
`combined` histogram Top-5 from `exp_20260518_005` (`0.553863`).

Deeper layers `18/21` and the naive `concat` feature are weak. This suggests
that simple channel mean/max ROI pooling from detector features is not enough
for cross-UAV target association.

## Decision

Do not integrate this YOLO ROI pooled embedding into B2/B3 fusion.

The next association method should use either:

- a dedicated ReID-style embedding trained or pre-trained for cross-view
  vehicle matching
- short-window temporal/track-aware association
- or a hybrid with motion/rolling priors and stronger appearance features

## Caveats

- This uses GT boxes for offline association diagnosis, not detector proposal
  boxes.
- The ROI pooling is simple mean+max pooling; it is not a learned ReID head.
- The `concat` result may be hurt by mixing weak deep-layer features with the
  useful `l15` feature.
- CUDA runs were executed outside the restricted sandbox to access Jetson GPU
  devices.

## Next Actions

- [ ] Try a lightweight vehicle ReID embedding if a feasible checkpoint/library
      is available locally.
- [ ] If no ReID model is available, test short-window track-aware association
      using predicted/GT-diagnostic tracklets.
- [ ] Keep `roi_topk_summary.csv` format as the standard association metric
      table.
