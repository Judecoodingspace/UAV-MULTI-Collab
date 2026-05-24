# exp_20260519_002_m3ot_reid_stability_and_proposal_probe

## Purpose

Validate whether the positive `gem_proj` ReID-head result from
`exp_20260519_001` is stable enough to move beyond GT ROI diagnostics, then
test whether it still works on YOLO detector proposals.

## Hypothesis

If `gem_proj` is a real cross-UAV association signal, it should:

- repeat its gain over `meanmax_l2` with a different training seed
- keep a positive Rank/mAP gain when GT boxes are replaced by detector B0/B1
  proposals matched to MOT GT for offline labeling

## Setup

- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Head checkpoint for proposal probe:
  `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt`
- Frozen YOLO layer: `15`
- ROI resize: `8 x 8`
- Stability train frames: `1-300`
- Stability test frames: `301-600`
- Proposal probe frames: `301-600`
- Proposal GT match IoU: `0.50`
- Device: Jetson `cuda:0`

## Code Change

Added:

```text
src/detection/yolo_reid.py
scripts/evaluate_m3ot_reid_proposal_association.py
```

Updated:

```text
scripts/train_m3ot_yolo_reid_head.py
```

The training script keeps the same CLI but now uses a deterministic variant
seed helper. The proposal evaluator runs YOLO B0/B1 proposals, matches them to
MOT GT for offline labels, extracts YOLO layer-15 ROI tensors, and compares
`meanmax_l2` against loaded `gem_proj`.

## Commands

Syntax check:

```bash
python -m py_compile \
  src/detection/yolo_reid.py \
  scripts/train_m3ot_yolo_reid_head.py \
  scripts/evaluate_m3ot_reid_proposal_association.py
```

CPU proposal smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_reid_proposal_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_002_cpu_proposal_smoke_301_310 \
  --frame-start 301 \
  --frame-end 310 \
  --layer 15 \
  --roi-size 8 \
  --eval-action-ids B0 B1 \
  --bbox-conf-thres 0.25 \
  --proposal-conf-thres 0.05 \
  --gt-match-iou-thres 0.50 \
  --device cpu
```

Stability repeat:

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
  --output-dir outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/stability_seed11_train300_test300 \
  --train-frame-start 1 \
  --train-frame-end 300 \
  --test-frame-start 301 \
  --test-frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --variants meanmax_l2 gem_proj \
  --epochs 12 \
  --batch-identities 12 \
  --instances-per-identity 4 \
  --seed 11 \
  --device cuda:0
```

Proposal probe:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_reid_proposal_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/proposal_probe_301_600 \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --eval-action-ids B0 B1 \
  --bbox-conf-thres 0.25 \
  --proposal-conf-thres 0.05 \
  --gt-match-iou-thres 0.50 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_002_cpu_proposal_smoke_301_310/
outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/stability_seed11_train300_test300/
outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/proposal_probe_301_600/
```

Key files:

```text
reid_variant_summary.csv
proposal_reid_summary.csv
proposal_detection_match_summary.csv
proposal_reid_rank_detail.csv
proposal_reid_pair_scores.csv
```

## Key Metrics

### Stage A: Seed-11 GT ROI Stability

| Variant | AUC | Rank-1 | Rank-3 | Rank-5 | mAP/MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `meanmax_l2` | 0.692201 | 0.260188 | 0.579937 | 0.771160 | 0.465448 |
| `gem_proj` | 0.799697 | 0.389498 | 0.701411 | 0.840125 | 0.575345 |

`gem_proj - meanmax_l2`:

```text
AUC    +0.107496
Rank-1 +0.129310
Rank-5 +0.068965
mAP    +0.109897
```

### Stage B: Detector Proposal Association

| Action | Variant | AUC | Rank-1 | Rank-3 | Rank-5 | mAP/MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `B0` | `meanmax_l2` | 0.701709 | 0.212598 | 0.517935 | 0.712161 | 0.422859 |
| `B0` | `gem_proj` | 0.786262 | 0.333333 | 0.661417 | 0.822397 | 0.536469 |
| `B1` | `meanmax_l2` | 0.710828 | 0.197531 | 0.479012 | 0.656790 | 0.394327 |
| `B1` | `gem_proj` | 0.786487 | 0.298765 | 0.616461 | 0.772016 | 0.499424 |

`gem_proj - meanmax_l2`:

| Action | Delta AUC | Delta Rank-1 | Delta Rank-5 | Delta mAP |
| --- | ---: | ---: | ---: | ---: |
| `B0` | +0.084553 | +0.120735 | +0.110236 | +0.113610 |
| `B1` | +0.075659 | +0.101234 | +0.115226 | +0.105097 |

Proposal/GT match summary:

| Action | Source | Proposals | Matched | Match Rate | Unique Tracks |
| --- | --- | ---: | ---: | ---: | ---: |
| `B0` | `m3ot_1_rgb` | 2494 | 1866 | 0.748196 | 24 |
| `B0` | `m3ot_2_rgb` | 3259 | 2516 | 0.772016 | 27 |
| `B1` | `m3ot_1_rgb` | 2856 | 1971 | 0.690126 | 24 |
| `B1` | `m3ot_2_rgb` | 3875 | 2685 | 0.692903 | 27 |

## Interpretation

Both planned gates passed.

The seed-11 repeat confirms that `gem_proj` is not a one-off seed artifact. It
again improves Rank-1, Rank-5, AUC, and mAP over `meanmax_l2`.

More importantly, the detector-proposal probe remains positive. `gem_proj`
works not only on GT ROIs but also on YOLO B0/B1 proposals that were matched to
MOT GT only for offline labeling. This removes the biggest caveat from
`exp_20260519_001`.

`B0/gem_proj` is currently stronger than `B1/gem_proj`. Low-confidence B1
adds more candidates and clutter, so its Rank-5 remains useful but lower than
B0. This suggests the first ReID-gated fusion should start conservatively with
B0 or high-quality B1 proposals, not all low-confidence proposals.

## Decision

Accept `gem_proj` as ready for a first ReID-gated cross-UAV B2/B3 association
experiment.

The next experiment should integrate ReID as an additional association gate,
not as a replacement for all existing quality guards.

## Caveats

- Proposal labels are still obtained by offline IoU matching to MOT GT.
- This experiment measures association quality, not final detection F1 after
  fusion.
- The ReID head was trained on GT ROIs, not detector proposals.
- B1 proposal clutter reduces retrieval quality; a proposal-quality filter may
  be needed before fusion.

## Next Actions

- [ ] Implement `ReID-gated B3`: base B0 plus cross-source proposals that pass
      detector confidence and ReID similarity thresholds.
- [ ] Sweep ReID similarity thresholds on frames `301-600`.
- [ ] Report detection precision/recall/F1 versus B0, image-space B2/B3, and
      proposal-only ReID gates.
