# exp_20260519_003_m3ot_reid_gated_fusion

## Purpose

Test whether the validated `gem_proj` ReID association signal can be converted
into actual detection-quality improvement for M3OT cross-UAV fusion.

The key design choice is conservative: ReID does not transfer `2/rgb` boxes
into `1/rgb` coordinates. It only uses `2/rgb` as semantic support for
promoting `1/rgb` local low-confidence proposals, so final output boxes remain
in the base `1/rgb` image plane.

## Hypothesis

If a `1/rgb` low-confidence proposal is not already covered by B0 and has
strong ReID support from same-frame `2/rgb`, promoting that local proposal
should improve recall with less precision loss than directly outputting all
low-confidence B1 proposals.

## Setup

- Source A / base: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B / support: `data/M3OT/2/rgb/val/2-08/img1`
- Weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- ReID head:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Frames: `301-600`
- Device: Jetson `cuda:0`
- Eval IoU: `0.50`
- Base B0 threshold: `0.25`
- Local proposal threshold: `0.05`
- ReID layer: YOLO layer `15`
- ROI resize: `8 x 8`

## Code Change

Added:

```text
scripts/run_m3ot_reid_gated_fusion.py
```

The script evaluates:

- `B0_BASE`
- `B1_LOCAL_LOWCONF`
- `IMAGE_B2_BASELINE`
- `IMAGE_B3_BASELINE`
- `REID_B3_TUNED@threshold`
- `REID_B2_RECALL@threshold`

## Commands

Syntax check:

```bash
python -m py_compile scripts/run_m3ot_reid_gated_fusion.py src/detection/yolo_reid.py
```

CPU smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/run_m3ot_reid_gated_fusion.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_003_cpu_smoke_301_310 \
  --frame-start 301 \
  --frame-end 310 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 0.75 \
  --b2-reid-thresholds 0.55 0.65 \
  --device cpu
```

Formal CUDA run:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/run_m3ot_reid_gated_fusion.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_003_m3ot_reid_gated_fusion_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 0.70 0.75 0.80 \
  --b2-reid-thresholds 0.55 0.60 0.65 0.70 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_003_cpu_smoke_301_310/
outputs/m3ot_reid/exp_20260519_003_m3ot_reid_gated_fusion_301_600_cuda/
```

Key files:

```text
run_metadata.csv
reid_gated_fusion_summary.csv
reid_gated_fusion_detail.csv
reid_support_pairs.csv
```

## Key Metrics

Formal frames `301-600`, base `1/rgb` GT.

| Action | Precision | Recall | F1 | Small Recall | Mean Promoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.848954 | 0.000000 |
| `B1_LOCAL_LOWCONF` | 0.688725 | 0.894904 | 0.778393 | 0.894904 | 0.000000 |
| `IMAGE_B2_BASELINE` | 0.325087 | 0.848954 | 0.470144 | 0.848954 | 0.000000 |
| `IMAGE_B3_BASELINE` | 0.748196 | 0.848954 | 0.795396 | 0.848954 | 0.000000 |
| `REID_B3_TUNED@0.65` | 0.745324 | 0.852138 | 0.795160 | 0.852138 | 0.063333 |
| `REID_B3_TUNED@0.70` | 0.746310 | 0.851228 | 0.795324 | 0.851228 | 0.043333 |
| `REID_B3_TUNED@0.75` | 0.747798 | 0.849864 | 0.795571 | 0.849864 | 0.013333 |
| `REID_B3_TUNED@0.80` | 0.747997 | 0.849409 | 0.795484 | 0.849409 | 0.006667 |
| `REID_B2_RECALL@0.55` | 0.736349 | 0.858963 | 0.792944 | 0.858963 | 0.233333 |
| `REID_B2_RECALL@0.60` | 0.741121 | 0.854413 | 0.793745 | 0.854413 | 0.133333 |
| `REID_B2_RECALL@0.65` | 0.745129 | 0.852593 | 0.795247 | 0.852593 | 0.070000 |
| `REID_B2_RECALL@0.70` | 0.746310 | 0.851228 | 0.795324 | 0.851228 | 0.043333 |

Best balanced row versus `B0_BASE`:

```text
REID_B3_TUNED@0.75
delta precision:    -0.000398
delta recall:       +0.000910
delta F1:           +0.000175
delta small recall: +0.000910
```

Best recall-first row versus `B0_BASE`:

```text
REID_B2_RECALL@0.55
delta precision:    -0.011847
delta recall:       +0.010009
delta F1:           -0.002452
delta small recall: +0.010009
```

## Interpretation

This experiment does not meet the planned success criteria for a strong
fusion claim.

Positive parts:

- ReID gating avoids the old image-space B2 failure. `IMAGE_B2_BASELINE`
  collapses precision to `0.325087`, while ReID-gated rows keep precision near
  B0.
- The conservative B3-style gate can add a tiny F1 improvement at threshold
  `0.75`.
- Recall-first gating can recover some additional targets: `REID_B2@0.55`
  improves recall by about `+0.010`.

Limitations:

- The balanced gain is too small for a main result.
- Recall-first gain comes with more false positives and lower F1.
- `B1_LOCAL_LOWCONF` shows there is recall headroom, but raw low-confidence
  proposals add many FP. The current ReID gate is not yet selective enough to
  convert that headroom into a strong F1 gain.

## Decision

Treat this as a useful but not paper-grade fusion result.

Do not claim that ReID-gated B2/B3 already solves real cross-UAV fusion.
Instead, keep the result as evidence that:

- image-space fusion is invalid
- ReID support is safer than image-space clustering
- the remaining bottleneck is proposal selection / calibration, not only
  association

## Caveats

- The ReID head was trained on GT ROIs, not detector proposals.
- Fusion only promotes base-source proposals; it does not solve cross-view
  geometric localization.
- All GT boxes in this M3OT slice are small under the current scale bucket
  thresholds, so small recall equals overall recall.

## Next Actions

- [ ] Train or fine-tune the ReID head with detector proposals and hard
      negatives, not only GT ROIs.
- [ ] Add proposal-quality calibration before ReID gating, such as score,
      size, and local uncertainty filters.
- [ ] Test a temporal ReID/track-aware gate so that support must persist across
      multiple frames before promotion.
