# exp_20260518_005_m3ot_appearance_topk_shortlist

## Purpose

Evaluate whether the simple RGB/HSV/edge appearance features from
`exp_20260518_004` are more useful as a Top-k shortlist than as a strict Top-1
cross-UAV association method.

This keeps the experiment focused on true multi-UAV target correspondence. GT
track IDs are used only to label offline matches.

## Hypothesis

Even if Top-1 matching is weak, the correct cross-UAV target may often appear
within Top-3 or Top-5. If so, simple appearance features could be used as a
candidate shortlist before a later guard, stronger feature, or fusion module.

## Setup

- Source A: `data/M3OT/1/rgb/val/1-08/img1`
- Source A GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Source B: `data/M3OT/2/rgb/val/2-08/img1`
- Source B GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Positive pair: same frame, same `track_id`
- Negative candidates: all same-frame `source_b` tracks with different
  `track_id`
- Features: RGB histogram, HSV histogram, edge histogram, combined concat
- Metrics: AUC, Top-1/3/5 accuracy, MRR, random Top-k baseline, lift vs random

## Code Change

Updated:

```text
scripts/diagnose_m3ot_appearance_association.py
```

New CLI flags:

```text
--negative-mode sampled|all
--top-k 1 3 5
```

New outputs:

```text
appearance_topk_summary.csv
appearance_rank_detail.csv
```

Updated concept explanations:

```text
EXPERIMENT_CONCEPTS.md
```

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
  --output-dir outputs/m3ot_appearance/exp_20260518_005_1_2_rgb_appearance_topk_n100 \
  --frame-start 1 \
  --frame-end 100 \
  --negative-mode all \
  --top-k 1 3 5
```

n600 full:

```bash
python scripts/diagnose_m3ot_appearance_association.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_appearance/exp_20260518_005_1_2_rgb_appearance_topk_n600 \
  --frame-start 1 \
  --frame-end 600 \
  --negative-mode all \
  --top-k 1 3 5
```

## Output

```text
outputs/m3ot_appearance/exp_20260518_005_1_2_rgb_appearance_topk_n100/
outputs/m3ot_appearance/exp_20260518_005_1_2_rgb_appearance_topk_n600/
```

Key files:

```text
appearance_summary.csv
appearance_topk_summary.csv
appearance_rank_detail.csv
appearance_pair_scores.csv
```

## Key Metrics

### n100 Top-k

| Feature | AUC | Top-1 | Top-3 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB | 0.835459 | 0.595789 | 0.806316 | 0.861053 | 0.721374 |
| HSV | 0.889731 | 0.698947 | 0.873684 | 0.917895 | 0.797262 |
| Edge | 0.678479 | 0.326316 | 0.623158 | 0.783158 | 0.512085 |
| Combined | 0.900087 | 0.741053 | 0.903158 | 0.917895 | 0.826649 |

### n600 Top-k

| Feature | AUC | Top-1 | Top-3 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB | 0.635934 | 0.245475 | 0.390508 | 0.488300 | 0.380935 |
| HSV | 0.699948 | 0.273731 | 0.453422 | 0.543929 | 0.413568 |
| Edge | 0.547452 | 0.121634 | 0.275938 | 0.408830 | 0.271039 |
| Combined | 0.702492 | 0.298455 | 0.441943 | 0.553863 | 0.427682 |

For n600, mean candidate count is `17.470419`. Combined Top-5 random baseline
is `0.346249`, so Top-5 lift is `1.599608`.

## Interpretation

The Top-k diagnostic confirms the same pattern as `exp_20260518_004`:

- Early frames are easy: n100 combined Top-3 is `0.903158` and Top-5 is
  `0.917895`.
- Full sequence is much harder: n600 combined Top-5 is only `0.553863`.
- HSV is the strongest single handcrafted feature family on n600.
- Combined features provide the best Top-1 but do not reach the planned Top-k
  threshold.

The full-sequence result fails the planned decision rule:

```text
required: top3 >= 0.65 or top5 >= 0.80
observed combined: top3 = 0.441943, top5 = 0.553863
observed hsv:      top3 = 0.453422, top5 = 0.543929
```

Therefore simple handcrafted appearance features are not reliable enough to
drive appearance-gated B2/B3 fusion.

## Decision

Reject the simple RGB/HSV/edge histogram path as the final association method.
Do not integrate these handcrafted features into B2/B3 fusion yet.

Accept Top-k diagnostics as useful evaluation infrastructure. The next
association experiment should use stronger ROI embeddings:

- YOLO backbone / ROI pooled feature
- lightweight ReID-style embedding
- or appearance plus a rolling/windowed spatial prior

## Caveats

- This uses GT crops, not detector proposal crops.
- GT track IDs are used only for offline labels and Top-k hit checks.
- OpenCV printed Jetson EGL/NvMap warnings in the restricted environment, but
  the CPU script completed and wrote all outputs.
- The current AUC implementation is quadratic and can be optimized with rank
  statistics if larger negative sets are tested.

## Next Actions

- [ ] Implement YOLO ROI pooled feature association diagnostic on the same
      positive/negative pair protocol.
- [ ] Keep Top-k/MRR metrics as the standard association diagnostic output.
- [ ] Only after ROI features pass Top-k thresholds, integrate association into
      proposal-rich fusion.
