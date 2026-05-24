# exp_20260518_004_m3ot_cross_uav_appearance_association

## Purpose

Test whether simple single-frame appearance features can associate the same
vehicle across M3OT `1/rgb` and `2/rgb` without relying on image-space IoU,
center distance, camera calibration, or a learned global coordinate mapping.

This is a diagnostic step toward true multi-UAV collaborative perception. GT
track IDs are used only to construct offline positive/negative pairs.

## Hypothesis

If same-target cross-UAV crops have more similar appearance than different
target crops, then appearance-aware association can replace the invalid raw
image-space B2/B3 clustering rule.

## Setup

- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Positive pair: same frame, same `track_id` across source A and source B
- Negative pair: same frame, different `track_id` across source A and source B
- Negative sampling: up to `5` negative candidates per positive pair
- Features:
  - RGB color histogram
  - HSV histogram
  - edge / gradient-orientation histogram
  - concatenated combined feature
- Similarity: cosine similarity
- Metrics:
  - ROC-AUC over positive vs negative pair scores
  - top-1 matching accuracy per `(frame, source-A track_id)` group

## Code Change

Added:

```text
scripts/diagnose_m3ot_appearance_association.py
```

The script reads MOT GT, crops source-A/source-B boxes, extracts simple
appearance features, writes pair-level cosine scores, and summarizes whether
positive pairs rank above negative pairs.

## Commands

Syntax check:

```bash
python -m py_compile scripts/diagnose_m3ot_appearance_association.py
```

n100 smoke:

```bash
python scripts/diagnose_m3ot_appearance_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_appearance/exp_20260518_004_1_2_rgb_appearance_n100 \
  --frame-start 1 \
  --frame-end 100 \
  --max-negative-per-positive 5
```

n600 full diagnostic:

```bash
python scripts/diagnose_m3ot_appearance_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_appearance/exp_20260518_004_1_2_rgb_appearance_n600 \
  --frame-start 1 \
  --frame-end 600 \
  --max-negative-per-positive 5
```

## Output

```text
outputs/m3ot_appearance/exp_20260518_004_1_2_rgb_appearance_n100/
outputs/m3ot_appearance/exp_20260518_004_1_2_rgb_appearance_n600/
```

Key files:

```text
appearance_summary.csv
appearance_pair_scores.csv
appearance_pair_scores_sample.csv
```

## Key Metrics

### n100 Smoke

| Feature | Positive | Negative | Pos Mean | Neg Mean | AUC | Top-1 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 475 | 2224 | 0.874499 | 0.690715 | 0.834982 | 0.658947 |
| HSV | 475 | 2224 | 0.893007 | 0.627700 | 0.873058 | 0.757895 |
| Edge | 475 | 2224 | 0.891374 | 0.841879 | 0.672283 | 0.421053 |
| Combined | 475 | 2224 | 0.885241 | 0.667039 | 0.885366 | 0.789474 |

### n600 Full Sequence

| Feature | Positive | Negative | Pos Mean | Neg Mean | AUC | Top-1 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 4530 | 22495 | 0.772043 | 0.666812 | 0.640115 | 0.349227 |
| HSV | 4530 | 22495 | 0.741660 | 0.597938 | 0.688676 | 0.398455 |
| Edge | 4530 | 22495 | 0.895797 | 0.877539 | 0.560415 | 0.228477 |
| Combined | 4530 | 22495 | 0.767749 | 0.648068 | 0.694796 | 0.413245 |

## Interpretation

The first 100 frames show a strong appearance signal: combined features reach
AUC `0.885366` and top-1 accuracy `0.789474`.

The full 600-frame sequence is much harder: combined AUC drops to `0.694796`
and top-1 accuracy to `0.413245`. HSV is the best single feature family with
AUC `0.688676`, while edge features alone are weak.

This means simple color/edge histograms contain real cross-UAV association
signal, but they are not reliable enough to directly replace the association
module in B2/B3 over the full sequence.

The result is still more promising than raw image-space association and global
coordinate mapping:

- image-space rule pass rate was `0.0`
- global affine/poly2 mapping test pass rate was `0.0`
- simple appearance combined AUC is `0.694796`

## Decision

Accept appearance-aware association as the next promising direction, but reject
simple RGB/HSV/edge histogram features as a final association method.

The next step should improve appearance association before plugging it into
semantic fusion:

- use candidate shortlists to avoid comparing against all same-frame negatives
- add spatial priors from rolling/windowed mapping if available
- test stronger ROI features from YOLO backbone or a lightweight ReID encoder
- evaluate top-k matching, not only top-1, because backend fusion can tolerate
  multiple candidate matches if later filtered by guards

## Caveats

- GT track IDs are used only for offline pair labeling.
- This diagnostic uses GT boxes, not detector prediction boxes.
- The result measures association separability, not final detection F1.
- OpenCV printed Jetson EGL/NvMap warnings in the restricted environment, but
  the script is CPU/OpenCV based and completed successfully.

## Next Actions

- [ ] Add top-k association diagnostics for `k=3/5`.
- [ ] Repeat with detector proposal crops instead of GT crops.
- [ ] Add YOLO ROI pooled features or another lightweight embedding baseline.
- [ ] If appearance matching becomes stable, integrate it as an association
      gate before mapped/proposal-rich B2/B3 fusion.
