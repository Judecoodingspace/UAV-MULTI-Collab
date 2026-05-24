# exp_20260524_006_temporal_proposal_quality_gate

## Purpose

Test the next lightweight proposal-quality direction after score/scalar/frozen
ROI probes failed: a source1-only temporal consistency gate trained with
Logistic / Elastic-Net Logistic on track-confirmed proposal labels.

## Hypothesis

Past-only pseudo-tracklet features should improve proposal validity prediction
over raw detector score while preserving positive retention under strict
time-block validation.

## Setup

- Device: CPU / NumPy fitting only; no new detector inference or ROI extraction
- Weights reference:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Dataset reference: `data/M3OT/1/rgb/val/1-08/img1`
- Labels:
  `outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv`
- Label config: `match_iou=0.50`, `persistence_window=3`
- Ambiguous rows: excluded
- Train: frames `1-200`
- Threshold selection: frames `201-250`, `251-300`, and `301-400`
- Test: frames `401-500`
- Stress: frames `501-600`
- Temporal pseudo-track matching: IoU `0.30`, max gap `5`
- Models:
  `score_only`, `temporal`, `scalar_temporal`, `temporal_elastic`,
  `scalar_temporal_elastic`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/train_m3ot_proposal_quality_head.py \
  --experiment-id exp_20260524_006_temporal_proposal_quality_gate \
  --label-csv outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_006_temporal_proposal_quality_gate \
  --device cpu \
  --frame-start 1 \
  --frame-end 600 \
  --match-iou 0.50 \
  --persistence-window 3 \
  --feature-sets score_only temporal scalar_temporal temporal_elastic scalar_temporal_elastic \
  --elastic-net-l1 0.001 \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-block 301 400 \
  --test-blocks 401 500 501 600 \
  --threshold-min 0.05 \
  --threshold-max 0.95 \
  --threshold-step 0.01 \
  --epochs 800 \
  --lr 0.05 \
  --l2 0.01
```

## Output

```text
outputs/m3ot_reid/exp_20260524_006_temporal_proposal_quality_gate/
```

Key files:

- `proposal_quality_model_metrics.csv`
- `proposal_quality_filter_summary.csv`
- `proposal_quality_feature_weights.csv`
- `proposal_quality_samples.csv`
- `run_metadata.json`

## Key Metrics

Strict pass rule is unchanged from the prior proposal-quality probes:
`301-400` and `401-500` must both satisfy positive retention `>=0.85`,
negative reject rate `>=0.30`, and kept precision `>=0.86`.

| Feature Set | Model | Threshold | Val AUC | Val Precision | Test AUC | Test Precision | Test Retention | Test Reject | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `score_only` | score | 0.08 | 0.662027 | 0.827670 | 0.828511 | 0.775681 | 0.995962 | 0.100840 | fail |
| `temporal` | L2 logistic | 0.27 | 0.727720 | 0.862543 | 0.850464 | 0.821549 | 0.985195 | 0.331933 | fail |
| `scalar_temporal` | L2 logistic | 0.43 | 0.668445 | 0.864069 | 0.890032 | 0.821749 | 0.986541 | 0.331933 | fail |
| `temporal_elastic` | elastic-net | 0.60 | 0.715515 | 0.865620 | 0.848298 | 0.842348 | 0.985195 | 0.424370 | fail |
| `scalar_temporal_elastic` | elastic-net | 0.68 | 0.652382 | 0.862338 | 0.889354 | 0.824916 | 0.989233 | 0.344538 | fail |

Stress block `501-600` remains the main failure mode. The best precision there
is only `0.367946` (`scalar_temporal_elastic`), despite retention `1.000000`.

Most interpretable positive temporal weights:

| Feature | L2 Temporal Weight | Elastic Temporal Weight |
| --- | ---: | ---: |
| `track_age` | 0.772555 | 0.611997 |
| `score_mean_w5` | 0.742641 | 0.686511 |
| `score_mean_w3` | 0.678964 | 0.618766 |
| `aspect_delta_rel` | 0.213232 | 0.229178 |
| `visibility_count_w5` | 0.161406 | 0.136984 |

Most interpretable negative temporal weights:

| Feature | L2 Temporal Weight | Elastic Temporal Weight |
| --- | ---: | ---: |
| `box_iou_prev` | -0.190550 | -0.135334 |
| `gap_since_last_match` | -0.165725 | -0.126627 |
| `score_std_w5` | -0.156525 | -0.104503 |
| `area_delta_rel` | -0.156099 | -0.172200 |

Elastic-Net zeroed `score_std_w3`; other temporal features remained nonzero at
`l1=0.001`.

## Interpretation

The temporal features are useful but not sufficient as a deployable gate.
Compared with raw score, `temporal_elastic` improves required-block mean
negative reject rate by `+0.276106` and reaches test `401-500` AUC `0.848298`,
but it still misses the precision guard on `401-500` (`0.842348 < 0.86`).

This is a partial positive diagnostic:

- temporal consistency contains real proposal-validity signal
- Elastic-Net gives a readable feature story
- strict block validation still catches the deployment risk
- `501-600` remains a severe prevalence/domain-shift stress block

## Failed Attempts / Caveats

- The run used CPU because it consumed existing label CSVs and did not perform
  new YOLO inference. CUDA sandbox warnings appeared when importing torch but
  did not affect the NumPy fit.
- No random split was used.
- No source2 support/ReID/view-relevance features were used.
- No tree ensemble was added yet; this card covers the primary interpretable
  supervised baseline.

## Decision

Do not integrate this temporal gate into fusion yet. Keep it as the strongest
source1-only proposal-quality diagnostic so far, and use it to guide the next
version of temporal-risk features or a small nonlinear/tree baseline.

## Next Actions

- [ ] Add a small non-linear control such as histogram gradient boosting if
      sklearn is available, or a shallow NumPy tree-like binning probe if not.
- [ ] Investigate why stable tracks still become false positives in `501-600`.
- [ ] Consider an adaptive threshold/drift guard before attempting fusion
      integration.
