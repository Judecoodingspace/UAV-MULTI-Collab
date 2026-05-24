# exp_20260519_006_m3ot_soft_tracklet_support_gate

## Purpose

Replace the hard `temporal_min_support` gate from
`exp_20260519_005` with an online soft tracklet support score.

The goal is to test whether decayed temporal support can keep true promoted
targets while filtering one-frame false positives, using the same validated
YOLO `gem_proj` ReID head. This experiment does not introduce OSNet or
ResNet18.

## Hypothesis

The hard temporal count is too coarse. A local proposal tracklet that
accumulates ReID support over nearby past frames should pass a soft threshold
more gracefully than requiring a fixed support count inside a window.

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
- Soft tracklet thresholds: `0.80`, `1.20`, `1.60`
- Soft tracklet decay: `0.85`
- Soft tracklet max gap: `5`
- Soft tracklet IoU threshold: `0.10`
- Soft tracklet center-distance factor: `2.0`

## Code Change

Updated:

```text
scripts/run_m3ot_reid_gated_fusion.py
```

New CLI flags:

```text
--soft-tracklet-gates
--soft-tracklet-thresholds
--soft-tracklet-decay
--soft-tracklet-max-gap
--soft-tracklet-iou-thres
--soft-tracklet-center-dist-diag-factor
```

New action suffix:

```text
_QMS  quality + mutual nearest neighbor + soft tracklet support
```

New summary fields:

```text
tracklet_score_threshold
mean_tracklet_score
mean_tracklet_age
```

New `reid_support_pairs.csv` fields:

```text
action_id
tracklet_score_threshold
tracklet_id
tracklet_score_before
tracklet_score_after
tracklet_frame_gap
tracklet_age
soft_temporal
```

Action naming:

```text
REID_B3_TUNED_QMS@0.65_s1.20
REID_B2_RECALL_QMS@0.60_s1.20
```

The soft tracklet state is online and past-looking only. Tracklets are local
to base `1/rgb` proposals and do not use GT track IDs or future frames. A
tracklet is matched only from earlier frames, so multiple proposals from the
same current frame cannot inflate a score.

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
  --output-dir outputs/m3ot_reid/exp_20260519_006_cpu_smoke_soft_tracklet_301_320 \
  --frame-start 301 \
  --frame-end 320 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.60 0.65 \
  --b2-reid-thresholds 0.55 0.60 \
  --enhanced-gates \
  --soft-tracklet-gates \
  --soft-tracklet-thresholds 0.80 1.20 \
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
  --output-dir outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --b3-reid-thresholds 0.60 0.65 0.70 \
  --b2-reid-thresholds 0.50 0.55 0.60 0.65 \
  --enhanced-gates \
  --soft-tracklet-gates \
  --soft-tracklet-thresholds 0.80 1.20 1.60 \
  --soft-tracklet-decay 0.85 \
  --soft-tracklet-max-gap 5 \
  --soft-tracklet-iou-thres 0.10 \
  --soft-tracklet-center-dist-diag-factor 2.0 \
  --device cuda:0
```

## Output

```text
outputs/m3ot_reid/exp_20260519_006_cpu_smoke_soft_tracklet_301_320/
outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda/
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

| Action | Precision | Recall | F1 | Mean Promoted | Mean Tracklet Score | Mean Tracklet Age | Delta F1 vs B0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_BASE` | 0.748196 | 0.848954 | 0.795396 | 0.000000 |  |  | 0.000000 |
| Previous best `REID_B3_TUNED_Q@0.65` | 0.746810 | 0.852138 | 0.796005 | 0.046667 |  |  | +0.000609 |
| Best B3 QMS `REID_B3_TUNED_QMS@0.65_s1.60` | 0.747899 | 0.850318 | 0.795827 | 0.016667 | 1.123890 | 7.154696 | +0.000431 |
| Best B2 QMS F1 `REID_B2_RECALL_QMS@0.60_s1.60` | 0.747204 | 0.851228 | 0.795832 | 0.033333 | 1.197454 | 7.154696 | +0.000436 |
| Best B2 QMS recall `REID_B2_RECALL_QMS@0.50_s0.80` | 0.741808 | 0.854868 | 0.794335 | 0.130000 | 1.197454 | 7.154696 | -0.001061 |

Best B3 QMS versus previous Q/QM:

```text
delta precision: +0.001089
delta recall:    -0.001820
delta F1:        -0.000178
```

Best B2 QMS F1 versus previous Q/QM:

```text
delta precision: +0.000394
delta recall:    -0.000910
delta F1:        -0.000173
```

Support-pair schema check:

```text
QMS support rows: 7602
QMS rows with tracklet_score_after: 7602
QMS accepted rows: 304
```

## Decision Rule Result

Main pass rule was not met:

```text
required: F1 >= 0.797000, recall >= 0.852000, precision >= 0.745000
best B3 QMS: F1 0.795827, recall 0.850318, precision 0.747899
```

Weak pass rule was not met:

```text
required: F1 >= 0.796005, precision > 0.746810, recall >= 0.851000
best B3 QMS: F1 0.795827, precision 0.747899, recall 0.850318
```

## Interpretation

Soft tracklet support behaved as a conservative precision filter. It reduced
promotions and raised precision versus the Q/QM row, but it lost enough recall
that F1 stayed below the previous best.

This is better than the hard QMT gate in the sense that it does not always
collapse to B0, but it still does not improve the balanced detector-quality
frontier. The temporal signal is usable, but the current hand-tuned score is
not calibrated well enough to decide which low-confidence proposals should be
promoted.

## Decision

Do not replace the current Q/QM baseline with QMS.

Record this as a mostly negative result for the current hand-tuned soft
tracklet gate. If temporal support is revisited, it should be through a learned
calibrator or a very narrow one-time threshold adjustment, not another broad
manual sweep.

## Failed Attempts / Caveats

- CPU smoke is wiring-only and produced expected Jetson sandbox CUDA/EGL
  warnings.
- Formal run used `cuda:0`.
- The QMS score is based on local base-source proposal tracklets only; it is
  not cross-UAV geometric tracking.
- The score uses ReID similarity as support strength and is online/past-looking
  only.
- The tested thresholds `0.80/1.20/1.60` did not beat Q/QM.

## Next Actions

- [ ] Keep `REID_B3_TUNED_Q@0.65` / `REID_B3_TUNED_QM@0.65` as the current
      weak best gated-fusion baseline.
- [ ] If tuning once, test a narrower soft score range around the current
      precision/recall boundary and stop if it remains below Q/QM.
- [ ] Prefer learned proposal-quality/ReID/tracklet calibration before adding
      OSNet or ResNet18 embedding ablations.
