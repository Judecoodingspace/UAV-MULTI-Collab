# exp_20260519_001_m3ot_yolo_reid_head

## Purpose

Test whether a lightweight trainable ReID head on frozen YOLO layer-15 ROI
features can improve M3OT `1/rgb` to `2/rgb` cross-UAV target association over
the previous no-training mean/max ROI pooling baseline.

## Hypothesis

Raw YOLO detector features are not optimized for cross-view identity matching,
but a small ReID adapter can learn a better embedding space while keeping the
YOLO detector frozen. GeM pooling plus a projection head trained with
batch-hard triplet loss and identity cross-entropy should improve Rank and mAP
over fixed mean/max pooling.

## Setup

- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Frozen YOLO layer: `15`
- ROI resize: `8 x 8`
- Train frames: `1-300`
- Test frames: `301-600`
- Train samples: `8738`
- Test samples: `5043`
- Train identities: `32`
- Device: Jetson `cuda:0`
- Loss:
  - batch-hard triplet loss, margin `0.3`
  - identity CE loss for projection-head variants
- Epochs: `12`

## Code Change

Added:

```text
scripts/train_m3ot_yolo_reid_head.py
```

The script caches frozen YOLO ROI tensors, trains selected lightweight heads,
then evaluates same-frame cross-source retrieval using cosine similarity.

## Command

Syntax check:

```bash
python -m py_compile scripts/train_m3ot_yolo_reid_head.py
```

CPU wiring smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_yolo_reid_head.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_001_cpu_smoke_n10 \
  --train-frame-start 1 \
  --train-frame-end 5 \
  --test-frame-start 6 \
  --test-frame-end 10 \
  --layer 15 \
  --roi-size 8 \
  --variants meanmax_l2 gem_l2 gem_proj attn_gem_proj part_attn_gem_proj \
  --epochs 1 \
  --batch-identities 2 \
  --instances-per-identity 2 \
  --device cpu
```

Formal CUDA run:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_yolo_reid_head.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda \
  --train-frame-start 1 \
  --train-frame-end 300 \
  --test-frame-start 301 \
  --test-frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --variants meanmax_l2 gem_l2 gem_proj attn_gem_proj part_attn_gem_proj \
  --epochs 12 \
  --batch-identities 12 \
  --instances-per-identity 4 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_001_cpu_smoke_n10/
outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/
```

Key files:

```text
run_metadata.csv
reid_variant_summary.csv
reid_training_history.csv
reid_rank_detail.csv
reid_pair_scores.csv
*_head.pt
cache_train_l15_r8_1_300.pt
cache_test_l15_r8_301_600.pt
```

## Key Metrics

Formal test split: frames `301-600`, `1276` source-A queries, `14728` pair
comparisons, mean candidate count `11.542320`.

| Variant | AUC | Rank-1 | Rank-3 | Rank-5 | MRR | mAP | GeM p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `meanmax_l2` | 0.692201 | 0.260188 | 0.579937 | 0.771160 | 0.465448 | 0.465448 | |
| `gem_l2` | 0.690301 | 0.265674 | 0.578370 | 0.766458 | 0.469463 | 0.469463 | 1.615732 |
| `gem_proj` | 0.790948 | 0.376959 | 0.687304 | 0.832288 | 0.568072 | 0.568072 | 2.163506 |
| `attn_gem_proj` | 0.778117 | 0.368339 | 0.666928 | 0.826803 | 0.553148 | 0.553148 | 2.150617 |
| `part_attn_gem_proj` | 0.790338 | 0.373824 | 0.696708 | 0.831505 | 0.564936 | 0.564936 | 2.360795 |

Best row versus `meanmax_l2`:

| Variant | Delta AUC | Delta Rank-1 | Delta Rank-5 | Delta mAP |
| --- | ---: | ---: | ---: | ---: |
| `gem_proj` | +0.098747 | +0.116771 | +0.061128 | +0.102624 |

## Interpretation

This is the first positive evidence that YOLO latent features can be adapted
for M3OT cross-UAV association when a lightweight ReID head is trained.

The important result is not GeM alone. `gem_l2` barely changes the fixed
mean/max baseline. The meaningful gain comes from learning a projection head
with ReID supervision. This supports the interpretation that the previous
failure was not simply "YOLO features are useless"; rather, raw detector
features need a learned ReID mapping before they are useful for cross-view
identity matching.

Attention did not beat the plain `gem_proj` row in this first run. The
part-based variant improves Rank-3 slightly but does not beat `gem_proj` on
Rank-1, Rank-5, mAP, or AUC. Keep both as follow-up ablations, not as current
main choices.

## Decision

Accept `gem_proj` as the current lightweight ReID-head baseline for true M3OT
cross-UAV association.

Do not yet integrate it into B2/B3 fusion. First run at least one validation
repeat or split variation, then evaluate it on detector proposals instead of GT
ROI boxes.

## Caveats

- This is still an offline GT-ROI association experiment.
- Training and testing use different frame ranges, but identities may overlap
  across time because the M3OT sequence has persistent track IDs.
- Evaluation uses same-frame source-A to source-B retrieval; it does not yet
  test detector proposal noise or missed detections.
- The `meanmax_l2` baseline here pools resized `8 x 8` ROI tensors, so it is
  comparable to but not bit-identical with `exp_20260518_006`.
- CUDA was required for the formal run and was executed outside the restricted
  Codex sandbox.

## Next Actions

- [ ] Repeat with one alternate train/test split or seed to check stability.
- [ ] Evaluate `gem_proj` on detector proposals instead of GT boxes.
- [ ] If proposal-level association remains strong, connect the ReID score as
      an additional B2/B3 association gate.
