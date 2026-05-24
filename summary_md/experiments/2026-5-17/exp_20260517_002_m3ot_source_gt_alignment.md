# exp_20260517_002_m3ot_source_gt_alignment

## Purpose

Diagnose whether M3OT `1/rgb/val/1-08` and `2/rgb/val/2-08` represent the same
targets across synchronized sources, and whether the current B2/B3 image-space
association rule could plausibly match those targets.

This experiment uses GT only for offline diagnosis. GT is not used by the
online semantic fusion algorithm.

## Hypothesis

The two sources may share target IDs, but their boxes are not in the same image
coordinate frame. If so, same-frame same-track GT pairs should exist, but their
image-space IoU should be near zero and normalized center distance should be
far above the current `0.30` threshold.

## Setup

- Source A: `m3ot_1_rgb`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `m3ot_2_rgb`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- MOT GT format: `frame, track_id, x, y, w, h, conf, class_id, visibility`
- Frames: `600`
- Current image-space rule:
  - IoU `>= 0.30`, or
  - center distance `<= 0.30 * mean bbox diagonal`

## Code Change

Added:

```text
scripts/analyze_m3ot_source_alignment.py
```

The script:

- reads two MOT-format GT files
- aligns by frame ID
- matches GT boxes by same `track_id`
- computes IoU, center distance, normalized center distance, and scale ratios
- reports how many same-target GT pairs would pass the current image-space
  B2/B3 association rule

## Command

```bash
python scripts/analyze_m3ot_source_alignment.py \
  --source-a-id m3ot_1_rgb \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_alignment/exp_20260517_002_1_2_rgb_gt_alignment \
  --iou-thres 0.30 \
  --center-dist-diag-factor 0.30
```

## Output

```text
outputs/m3ot_alignment/exp_20260517_002_1_2_rgb_gt_alignment/
```

Files:

```text
gt_id_overlap_summary.csv
gt_id_overlap_by_frame.csv
gt_pair_offset_detail.csv
sample_pair_matches.csv
```

## Key Metrics

| Metric | Value |
| --- | ---: |
| Frames | 600 |
| Frames with shared IDs | 551 |
| Frame rate with shared IDs | 0.918333 |
| Source A GT rows | 5738 |
| Source B GT rows | 8043 |
| Same-frame same-track pairs | 4530 |
| Shared over source A | 0.789474 |
| Shared over source B | 0.563223 |
| Shared over union | 0.489677 |
| IoU mean | 0.000000 |
| IoU p50 | 0.000000 |
| IoU p90 | 0.000000 |
| Center distance mean px | 262.212563 |
| Center distance p50 px | 237.146455 |
| Center distance p90 px | 453.861444 |
| Normalized center distance mean | 12.626711 |
| Normalized center distance p50 | 11.347428 |
| Normalized center distance p90 | 21.202665 |
| Current rule pass rate | 0.000000 |

## Interpretation

M3OT `1/rgb` and `2/rgb` do share many same-frame same-track targets. Therefore
they are suitable for studying true cross-source target correspondence.

However, their bounding boxes are not in the same image coordinate frame:

- same-target GT IoU is zero across all matched pairs
- median normalized center distance is `11.35`, far above the current `0.30`
  threshold
- no same-target GT pair passes the current B2/B3 image-space association rule

This explains `exp_20260517_001`: direct image-space fusion across `1/rgb` and
`2/rgb` made B2_RECALL generate many false positives. The association premise
was wrong, not the detector.

## Decision

Accept M3OT `1/rgb` and `2/rgb` as true cross-source same-target data. Reject
raw image-space IoU/center-distance association for these sources.

The next true multi-source fusion step must add a cross-source alignment
mechanism, such as dataset-provided geometry, learned/estimated homography,
track-ID-derived diagnostic mapping, or appearance-assisted association.

## Caveats

- GT track IDs were used only for offline diagnosis.
- This experiment does not implement an online deployable association method.
- It does not prove which geometry-aware method is best.

## Next Actions

- [ ] Inspect M3OT metadata and paper for camera geometry or calibration.
- [ ] Try same-source RGB/IR alignment if RGB/IR shares a closer image plane.
- [ ] Prototype a geometry-aware or track-diagnostic association baseline.
