# exp_20260519_005_m3ot_temporal_quality_gate

## Purpose

Test the next minimal fix after `exp_20260519_003/004`: keep the validated
GT-ROI `gem_proj` ReID head, but add proposal-quality, mutual-nearest-neighbor,
and temporal-persistence gates before promoting base `1/rgb` low-confidence
proposals.

The goal is to check whether the fusion bottleneck is mainly noisy proposal
promotion rather than ReID embedding training.

## Hypothesis

If many false promotions come from weak local/support proposals or ambiguous
single-frame matches, then quality and mutual gates should improve F1 by
reducing FP, while temporal persistence should further improve precision if
true support is stable across nearby frames.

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
- Layer: YOLO layer `15`
- ROI size: `8 x 8`
- Base threshold: `0.25`
- Proposal threshold: `0.05`
- Enhanced gates enabled:
  - quality local min score: `0.08`
  - quality support min score: `0.25`
  - mutual min margin: `0.03`
  - temporal window: `5`
  - temporal min support: `2`
  - temporal track IoU: `0.30`

## Code Change

Updated:

```text
scripts/run_m3ot_reid_gated_fusion.py
```

New CLI flags:

```text
--enhanced-gates
--quality-local-min-score
--quality-support-min-score
--quality-min-area
--quality-max-area-frac
--quality-min-aspect
--quality-max-aspect
--quality-edge-margin
--mutual-min-margin
--temporal-window
--temporal-min-support
--temporal-track-iou-thres
```

New action suffixes:

```text
_Q    proposal-quality gate
_QM   quality + mutual nearest neighbor
_QMT  quality + mutual nearest neighbor + temporal persistence
```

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
  --output-dir outputs/m3ot_reid/exp_20260519_005_cpu_smoke_temporal_quality_301_310 \
  --frame-start 301 \
  --frame-end 310 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 0.75 \
  --b2-reid-thresholds 0.55 0.65 \
  --enhanced-gates \
  --temporal-window 5 \
  --temporal-min-support 2 \
  --device cpu
```

Formal CUDA run:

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
  --output-dir outputs/m3ot_reid/exp_20260519_005_m3ot_temporal_quality_gate_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.65 0.70 0.75 0.80 \
  --b2-reid-thresholds 0.55 0.60 0.65 0.70 \
  --enhanced-gates \
  --temporal-window 5 \
  --temporal-min-support 2 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_005_cpu_smoke_temporal_quality_301_310/
outputs/m3ot_reid/exp_20260519_005_m3ot_temporal_quality_gate_301_600_cuda/
```

Key files:

```text
reid_gated_fusion_summary.csv
reid_gated_fusion_detail.csv
reid_support_pairs.csv
run_metadata.csv
```

## Key Metrics

Formal frames `301-600`, base `1/rgb` GT.

| Action | Precision | Recall | F1 | Mean Promoted | Delta F1 vs B0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.000000 | 0.000000 |
| `REID_B3_TUNED@0.75` | 0.747798 | 0.849864 | 0.795571 | 0.013333 | +0.000175 |
| `REID_B3_TUNED_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 |
| `REID_B3_TUNED_QM@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 |
| `REID_B3_TUNED_QMT@0.65` | 0.748196 | 0.848954 | 0.795396 | 0.000000 | 0.000000 |
| `REID_B2_RECALL@0.55` | 0.736349 | 0.858963 | 0.792944 | 0.233333 | -0.002452 |
| `REID_B2_RECALL_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 |
| `REID_B2_RECALL_QM@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 | +0.000609 |
| `REID_B2_RECALL_QMT@0.60` | 0.748098 | 0.849864 | 0.795740 | 0.010000 | +0.000344 |

Best balanced row:

```text
REID_B3_TUNED_Q@0.65 / REID_B3_TUNED_QM@0.65
delta precision: -0.001386
delta recall:    +0.003184
delta F1:        +0.000609
```

## Interpretation

The quality gate improves the previous best F1 but the gain remains small.
It confirms that proposal-quality filtering helps, but does not create a
paper-grade fusion result by itself.

The mutual nearest-neighbor gate had no additional effect after quality
filtering in this setting: `Q` and `QM` rows are identical at the tested
thresholds. This means the accepted quality-filtered matches were already
mutual or passed the margin condition.

The temporal persistence gate is currently too strict. B3 `QMT` promotes
nothing, and B2 `QMT` only promotes very few boxes. It protects precision but
mostly collapses back toward B0, so the first temporal version needs a softer
track score rather than a hard support count.

## Decision

Keep quality gating as a useful but weak improvement. Do not claim final
true-fusion success.

Do not keep the current hard temporal persistence rule as the main policy.
Next test should use a softer temporal score or tracklet-level accumulation,
for example promoting if a local track has accumulated enough support over a
window, rather than requiring the current box to have a hard count immediately.

## Caveats

- This temporal gate uses image-space IoU between base-source local proposals
  across nearby frames as a lightweight local-track proxy; it does not solve
  cross-UAV geometry.
- The temporal rule is online/past-looking and does not use GT track IDs.
- The success threshold from the plan (`F1 +0.005`) was not met.

## Next Actions

- [ ] Replace hard `temporal_min_support` with a soft accumulated support score
      over local proposal tracklets.
- [ ] Sweep quality thresholds around local score `0.06-0.12` and support
      score `0.20-0.35`.
- [ ] Only after a stronger gate is found, compare YOLO `gem_proj` against
      OSNet/ResNet18 embeddings under the same gate.
