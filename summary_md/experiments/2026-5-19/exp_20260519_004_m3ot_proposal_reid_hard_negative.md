# exp_20260519_004_m3ot_proposal_reid_hard_negative

## Purpose

Test whether training the ReID head directly on detector proposals, including
unmatched hard-negative/background proposals, improves M3OT cross-UAV proposal
association enough to justify another ReID-gated B2/B3 fusion sweep.

This follows `exp_20260519_003`, where ReID-gated fusion was safer than raw
image-space B2 but produced only a tiny balanced F1 gain. The suspected
bottleneck was mismatch between GT-ROI ReID training and detector-proposal
inference.

## Hypothesis

If GT-ROI training is the main bottleneck, then proposal-trained ReID heads
should improve B1 proposal association over the old GT-ROI `gem_proj` head,
especially on Rank-5 or mAP, and the best head should then be worth plugging
back into `run_m3ot_reid_gated_fusion.py`.

## Setup

- Base source: `data/M3OT/1/rgb/val/1-08/img1`
- Support source: `data/M3OT/2/rgb/val/2-08/img1`
- GT: sequence-local MOT `gt.txt` for both sources
- Detector weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Baseline ReID head:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Train frames: `1-300`
- Test frames: `301-600`
- Train proposals: `B1`, confidence `0.05`
- Eval proposals: `B0`, `B1`
- Layer: YOLO layer `15`
- ROI size: `8 x 8`
- Device: Jetson `cuda:0`
- Seed: `7`

Training data:

| Split | Action | Source | Samples | Matched | Unmatched | Match Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| train | B1 | m3ot_1_rgb | 3808 | 3011 | 797 | 0.790704 |
| train | B1 | m3ot_2_rgb | 5750 | 4711 | 1039 | 0.819304 |
| test | B0 | m3ot_1_rgb | 2494 | 1866 | 628 | 0.748196 |
| test | B0 | m3ot_2_rgb | 3259 | 2516 | 743 | 0.772016 |
| test | B1 | m3ot_1_rgb | 2856 | 1971 | 885 | 0.690126 |
| test | B1 | m3ot_2_rgb | 3875 | 2685 | 1190 | 0.692903 |

## Code Change

Added:

```text
scripts/train_m3ot_proposal_reid_head.py
```

The script reuses the existing proposal evaluator's detector-proposal cache and
association metrics, then trains:

- `proposal_matched_gem_proj`: identity CE + batch-hard triplet on matched
  detector proposals
- `proposal_bgneg_gem_proj`: same matched proposal training plus unmatched
  proposals as background negatives

It writes trained checkpoints under:

```text
trained_head_checkpoints/
```

## Commands

Syntax check:

```bash
python -m py_compile \
  scripts/train_m3ot_proposal_reid_head.py \
  scripts/evaluate_m3ot_reid_proposal_association.py \
  scripts/run_m3ot_reid_gated_fusion.py \
  src/detection/yolo_reid.py
```

CPU smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_proposal_reid_head.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --baseline-head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_004_cpu_smoke_proposal_reid \
  --train-frame-start 1 \
  --train-frame-end 10 \
  --test-frame-start 11 \
  --test-frame-end 20 \
  --layer 15 \
  --roi-size 8 \
  --variants proposal_matched_gem_proj proposal_bgneg_gem_proj \
  --epochs 1 \
  --batch-identities 2 \
  --instances-per-identity 2 \
  --device cpu
```

Formal CUDA run:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python -u scripts/train_m3ot_proposal_reid_head.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --baseline-head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_004_m3ot_proposal_reid_hard_negative_cuda \
  --train-frame-start 1 \
  --train-frame-end 300 \
  --test-frame-start 301 \
  --test-frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --variants proposal_matched_gem_proj proposal_bgneg_gem_proj \
  --epochs 12 \
  --batch-identities 12 \
  --instances-per-identity 4 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_004_cpu_smoke_proposal_reid/
outputs/m3ot_reid/exp_20260519_004_m3ot_proposal_reid_hard_negative_cuda/
```

Key files:

```text
proposal_reid_variant_summary.csv
proposal_reid_training_history.csv
proposal_reid_training_sample_summary.csv
proposal_reid_rank_detail.csv
proposal_reid_pair_scores.csv
trained_head_checkpoints/proposal_matched_gem_proj_head.pt
trained_head_checkpoints/proposal_bgneg_gem_proj_head.pt
```

## Key Metrics

Formal frames `301-600`.

| Action | Variant | AUC | Rank-1 | Rank-5 | mAP |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | `meanmax_l2` | 0.701709 | 0.212598 | 0.712161 | 0.422859 |
| B0 | `gt_roi_gem_proj_baseline` | 0.786262 | 0.333333 | 0.822397 | 0.536469 |
| B0 | `proposal_matched_gem_proj` | 0.763662 | 0.348206 | 0.768154 | 0.530276 |
| B0 | `proposal_bgneg_gem_proj` | 0.777188 | 0.318460 | 0.796150 | 0.518598 |
| B1 | `meanmax_l2` | 0.710828 | 0.197531 | 0.656790 | 0.394327 |
| B1 | `gt_roi_gem_proj_baseline` | 0.786487 | 0.298765 | 0.772016 | 0.499424 |
| B1 | `proposal_matched_gem_proj` | 0.764342 | 0.322634 | 0.718519 | 0.499543 |
| B1 | `proposal_bgneg_gem_proj` | 0.782054 | 0.289712 | 0.746502 | 0.486213 |

Deltas versus old GT-ROI `gem_proj` baseline:

| Action | Variant | Delta AUC | Delta Rank-1 | Delta Rank-5 | Delta mAP |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | `proposal_matched_gem_proj` | -0.022600 | +0.014873 | -0.054243 | -0.006193 |
| B1 | `proposal_matched_gem_proj` | -0.022145 | +0.023869 | -0.053497 | +0.000119 |
| B0 | `proposal_bgneg_gem_proj` | -0.009074 | -0.014873 | -0.026247 | -0.017871 |
| B1 | `proposal_bgneg_gem_proj` | -0.004433 | -0.009053 | -0.025514 | -0.013211 |

## Interpretation

The association gate did not pass.

The matched-proposal head slightly improves Rank-1 on B0/B1, and B1 mAP is
effectively tied with the old GT-ROI head, but it loses substantial Rank-5.
The background-negative head recovers some AUC and Rank-5 versus matched-only,
but still does not beat the old GT-ROI `gem_proj` head on the planned B1 mAP or
Rank-5 criteria.

This means detector-proposal training alone is not the missing piece. The old
GT-ROI `gem_proj` remains the better proposal association baseline for the
current single-frame setup.

## Decision

Reject this as the next fusion head. Do not run a full ReID-gated B2/B3 fusion
sweep with these proposal-trained heads.

Use this result as evidence that the bottleneck is not solved by simple
proposal-level hard-negative training. The next experiment should add
temporal/track-aware support or stronger proposal-quality calibration before
another final detection-quality fusion sweep.

## Caveats

- Training used only B1 proposals from frames `1-300`.
- The background-negative loss only repels unmatched proposals from matched
  identities; it does not model temporal consistency.
- This is still single-frame same-time source-A to source-B retrieval.
- CUDA formal run required escalated execution because the default Codex
  sandbox hides Jetson GPU device nodes.

## Next Actions

- [ ] Implement a temporal ReID/track-aware gate where support must persist
      across a short frame window before promotion.
- [ ] Optionally test proposal-quality calibration using local score, size,
      matched-IoU proxy, and NMS neighborhood features before promotion.
