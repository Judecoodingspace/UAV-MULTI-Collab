# exp_20260520_004_calibrator_feature_diagnostics

## Purpose

Diagnose whether the existing 16 calibrator features contain enough stable
signal to support promote/reject decisions under the distribution drift exposed
by the failed budget/calibration experiments.

This is the P2 low-cost feature ablation step. It does not train a new model
and does not run fusion.

## Hypothesis

If the decision failures are mainly signal-layer failures, then single-feature
AUC and block stability should reveal weak or unstable promotion features. In
particular, if `reid_similarity` and `reid_margin` are weak, a ReID feature
upgrade becomes more justified.

## Setup

Inputs:

```text
outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv
outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/calibrator_samples.csv
```

Blocks:

| Block | Frames |
| --- | --- |
| train | 1-200 |
| calib | 201-250 |
| val_old | 251-300 |
| val_new | 301-400 |
| test_401_500 | 401-500 |
| test_501_600 | 501-600 |

## Code Change

Added:

```text
scripts/analyze_m3ot_calibrator_features.py
```

The script computes:

- overall single-feature AUC
- per-block single-feature AUC
- block-level AUC stability
- Pearson correlation matrix
- collinear feature pairs where `|r| > 0.85`

For each feature, it reports both raw `auc` and `best_auc = max(auc, 1-auc)`,
so inverse-direction signals are not hidden.

## Command

```bash
python scripts/analyze_m3ot_calibrator_features.py \
  --input-csv \
    outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv \
    outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics \
  --blocks 1 200 201 250 251 300 301 400 401 500 501 600 \
  --corr-threshold 0.85
```

Syntax check:

```bash
python -m py_compile scripts/analyze_m3ot_calibrator_features.py
```

## Output

```text
outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics/
```

Key files:

```text
feature_auc_overall.csv
feature_auc_by_block.csv
feature_auc_block_stability.csv
feature_correlation_matrix.csv
feature_collinearity_pairs.csv
feature_diagnostics_summary.json
```

## Key Metrics

Total labeled candidate rows:

```text
samples: 2464
positive: 1044
negative: 1420
```

Top overall features:

| Rank | Feature | AUC | Best AUC | Positive Mean | Negative Mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `temporal_count` | 0.788695 | 0.788695 | 2.191571 | 1.111268 |
| 2 | `local_aspect` | 0.726299 | 0.726299 | 1.775803 | 1.304117 |
| 3 | `reid_similarity` | 0.629772 | 0.629772 | 0.484153 | 0.430318 |
| 4 | `tracklet_score_after` | 0.618156 | 0.618156 | 1.490136 | 1.191387 |
| 5 | `local_quality` | 0.617959 | 0.617959 | 0.773946 | 0.538028 |

Weakest overall features:

| Feature | AUC | Best AUC | Direction |
| --- | ---: | ---: | --- |
| `support_score` | 0.495916 | 0.504084 | lower_positive |
| `mutual` | 0.504754 | 0.504754 | higher_positive |
| `reid_margin` | 0.508759 | 0.508759 | higher_positive |
| `support_quality` | 0.521585 | 0.521585 | higher_positive |
| `support_edge_distance` | 0.471167 | 0.528833 | lower_positive |

Block-stability highlights:

| Feature | Mean Block Best AUC | Std | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| `local_aspect` | 0.736534 | 0.075590 | 0.650000 | 0.855607 |
| `temporal_count` | 0.733644 | 0.098801 | 0.533333 | 0.828140 |
| `reid_similarity` | 0.640176 | 0.107579 | 0.520225 | 0.850000 |
| `reid_margin` | 0.547992 | 0.030314 | 0.521130 | 0.614055 |

Collinearity:

```text
|corr| > 0.85 pairs: 0
```

## Interpretation

The strongest existing signal is not the ReID similarity itself; it is
`temporal_count`, followed by box-shape/quality cues such as `local_aspect`.
This supports the revised direction toward temporal/proposal-quality feature
engineering.

The current `gem_proj` ReID similarity is only a medium promote/reject signal:
overall AUC is `0.629772`, and block best-AUC ranges from `0.520225` to
`0.850000`. `reid_margin` is especially weak at `0.508759` overall, so it should
not be trusted as a precision-risk proxy without redesign.

Support-side confidence and mutual-nearest-neighbor are nearly uninformative
for promotion labels in this candidate table. This helps explain why simple
budget risk proxies based on support score or margin failed.

## Decision

Accept P2 as completed.

Proceed next with P1 pseudo-temporal feature expansion before starting a full
OSNet replacement. The P2 result does justify a future ReID ablation, but the
highest-signal path is to strengthen temporal/proposal-quality features first.

## Failed Attempts / Caveats

- The `test_501_600` block has only four positive samples, so its per-block AUC
  values are high-variance diagnostics, not standalone conclusions.
- AUC is candidate-level, not final detection F1.
- Pearson collinearity found no extreme `|r| > 0.85` pairs, but nonlinear
  redundancy may still exist.

## Next Actions

- [ ] Implement P1 pseudo-temporal features using local/support box matching
      across adjacent frames.
- [ ] Include `temporal_count`, `local_aspect`, and `reid_similarity` as
      reference features when comparing temporal feature gains.
- [ ] Do not use `reid_margin`, `support_score`, or `mutual` as primary
      precision-risk proxies without redesign.
