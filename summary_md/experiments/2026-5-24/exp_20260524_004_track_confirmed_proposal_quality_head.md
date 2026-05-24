# exp_20260524_004_track_confirmed_proposal_quality_head

## Purpose

Test whether deployable source1-only proposal features can predict the
track-confirmed proposal-validity oracle from `exp_20260524_003`.

## Hypothesis

Frozen YOLO ROI features plus proposal scalar features should beat raw detector
score at keeping track-confirmed proposals while rejecting invalid proposals.

## Setup

- Device: Jetson `cuda:0` formal run
- Weights: `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Weight class map: single M3OT vehicle class `0`
- Dataset: `data/M3OT/1/rgb/val/1-08/img1`
- Labels: `outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv`
- Label config: `match_iou=0.50`, `persistence_window=3`
- Ambiguous rows: excluded from train/eval
- Train: `1-200`
- Threshold selection: `201-250`, `251-300`, and validation `301-400`
- Test: `401-500`, stress `501-600`
- Feature sets: `score_only`, `scalar`, `roi_meanmax`, `roi_scalar`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/train_m3ot_proposal_quality_head.py \
  --label-csv outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_004_track_confirmed_proposal_quality_head \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600 \
  --match-iou 0.50 \
  --persistence-window 3 \
  --layer 15 \
  --roi-size 8 \
  --feature-sets score_only scalar roi_meanmax roi_scalar \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-block 301 400 \
  --test-blocks 401 500 501 600
```

## Output

```text
outputs/m3ot_reid/exp_20260524_004_track_confirmed_proposal_quality_head/
```

Files:

- `proposal_quality_samples.csv`
- `proposal_quality_feature_cache.npz`
- `proposal_quality_model_metrics.csv`
- `proposal_quality_threshold_selection.csv`
- `proposal_quality_filter_by_block.csv`
- `proposal_quality_filter_summary.csv`
- `high_conf_fp_reduction.csv`
- `run_metadata.json`

## Key Metrics

Pass rule: `301-400` and `401-500` must both reach positive retention
`>=0.85`, negative reject rate `>=0.30`, and kept precision `>=0.86`. The main
`roi_scalar` row also must improve mean negative reject rate over `score_only`
by at least `+0.10`.

| Feature Set | Selected Threshold | Decision | Mean Reject Gain vs Score | Notes |
| --- | ---: | --- | ---: | --- |
| `score_only` | 0.080000 | fail | 0.000000 | no guarded threshold passed |
| `scalar` | 0.140000 | fail | -0.041186 | no guarded threshold passed |
| `roi_meanmax` | 0.180000 | fail | +0.169940 | improves reject rate, fails precision on `401-500` |
| `roi_scalar` | 0.160000 | fail | +0.166227 | improves reject rate, fails precision on `401-500` |

Representative block metrics:

| Feature Set | Block | AUC | Kept Precision | Positive Retention | Negative Reject |
| --- | --- | ---: | ---: | ---: | ---: |
| `score_only` | `301-400` | 0.662027 | 0.827670 | 0.988406 | 0.174419 |
| `score_only` | `401-500` | 0.828511 | 0.775681 | 0.995962 | 0.100840 |
| `roi_scalar` | `301-400` | 0.626540 | 0.860922 | 0.974879 | 0.368217 |
| `roi_scalar` | `401-500` | 0.813548 | 0.802617 | 0.990579 | 0.239496 |
| `roi_scalar` | `501-600` | 0.517309 | 0.367925 | 0.957055 | 0.121311 |

High-confidence unconfirmed FP reduction remains weak for the ROI heads:

| Feature Set | `301-400` | `401-500` | `501-600` |
| --- | ---: | ---: | ---: |
| `score_only` | 0.000000 | 0.000000 | 0.000000 |
| `roi_meanmax` | 0.040541 | 0.086667 | 0.058182 |
| `roi_scalar` | 0.033784 | 0.073333 | 0.058182 |

## Interpretation

The source1-only frozen-feature probe does not produce a deployable
proposal-quality gate. ROI features improve negative rejection over raw score
while preserving recall, but the kept precision on `401-500` is far below the
`0.86` guard. The stress block `501-600` is worse: precision collapses and AUC
is near random for `roi_scalar`.

The result narrows the diagnosis:

- The track-confirmed oracle label is useful.
- Raw detector score is not enough.
- Simple scalar features and frozen layer-15 ROI mean/max features are still
  not enough to learn the oracle robustly.
- Do not integrate this head before source2 support or YOLO loss.

## Failed Attempts / Caveats

- CPU smoke only verified schema:
  `outputs/m3ot_reid/exp_20260524_004_smoke_proposal_quality_head_1_20_cpu/`.
- The fallback threshold selection now reports the best mean-F1 threshold when
  no threshold passes, while preserving the `no_threshold_passed_selection_guards`
  rule.
- The model is a NumPy logistic probe, not a trained YOLO auxiliary head.
- No source2, ReID, or view relevance was used.

## Decision

Rejected as a deployable proposal-quality gate. Keep as a useful negative
diagnostic: frozen ROI/scalar features have some reject-rate signal but do not
meet the precision guard.

## Next Actions

- [ ] Do not connect this model to fusion.
- [ ] Do not modify YOLO loss from this result.
- [ ] Next experiment should either add stronger temporal/proposal features
  before support matching or design a true detector-head auxiliary training
  experiment with strict block validation.
