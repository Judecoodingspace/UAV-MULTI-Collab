# exp_20260524_002_view_relevance_predictor_probe

## Purpose

Test whether lightweight, deployable, non-GT features can predict the three
gates that were missing from previous M3OT promotion experiments:

- `local_validity_score`: whether the local low-confidence proposal is a real
  target.
- `view_relevance_score`: whether the local target is visible in the support
  UAV at the same frame.
- `support_match_score`: whether the selected support proposal is the same
  track as the local target.

The experiment also runs an oracle ablation to quantify how much each GT layer
could contribute if it were perfectly known.

## Hypothesis

The previous failure is mostly caused by missing local-validity and
view-relevance gates, not by the final ReID score alone. If that is true:

- oracle `local_valid` should dominate promotion-label prediction;
- oracle `target_visible_in_support` should help but not fully replace
  local-validity;
- non-GT proxy models should show some signal for local validity, but support
  same-track prediction should remain unstable on held-out blocks.

## Setup

- Device: CPU-only table probe; no detector or ReID inference is run.
- CUDA / torch: not used.
- Dataset: M3OT `1/rgb` target and `2/rgb` support candidate rows.
- Candidate source:
  `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- Audit source:
  `outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv`
- Train frames: `1-200`
- Threshold candidate blocks: `201-250`, `251-300`
- Validation guard: `301-400`
- Test blocks: `401-500`, `501-600`
- Precision guard for oracle promotion ablation: `0.86`
- Rows: `2464`
- Non-GT proxy feature count: `41`

## Command

```bash
python scripts/run_m3ot_view_relevance_predictor_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --audit-csv outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv \
  --output-dir outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe \
  --frame-start 1 \
  --frame-end 600 \
  --support-high-conf 0.50 \
  --precision-guard 0.86
```

## Output

```text
outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/
```

Key files:

```text
sample_split_summary.csv
predictor_target_auc.csv
predictor_logistic_metrics.csv
predictor_scores.csv
oracle_ablation_feature_auc.csv
oracle_ablation_threshold_selection.csv
oracle_ablation_logistic_metrics.csv
oracle_ablation_summary.csv
run_metadata.json
```

## Key Metrics

### Split Prevalence

| Split | Rows | Promote Positive Rate | Local Valid Rate | Target Visible In Support | Same-Track Support |
| --- | ---: | ---: | ---: | ---: | ---: |
| overall | 2464 | 0.423701 | 0.423701 | 0.331169 | 0.126218 |
| train 1-200 | 884 | 0.364253 | 0.364253 | 0.341629 | 0.131222 |
| validation 301-400 | 432 | 0.379630 | 0.379630 | 0.134259 | 0.011574 |
| test 401-500 | 228 | 0.184211 | 0.184211 | 0.052632 | 0.008772 |
| test 501-600 | 64 | 0.062500 | 0.062500 | 0.031250 | 0.000000 |

### Non-GT Predictor Probe

| Target | Split | AUC | Precision @0.50 | Recall @0.50 | F1 @0.50 |
| --- | --- | ---: | ---: | ---: | ---: |
| `local_valid` | validation 301-400 | 0.768452 | 0.585859 | 0.707317 | 0.640884 |
| `local_valid` | test 401-500 | 0.743472 | 0.284404 | 0.738095 | 0.410596 |
| `local_valid` | test 501-600 | 0.983333 | 0.266667 | 1.000000 | 0.421053 |
| `target_visible_in_support` | validation 301-400 | 0.582796 | 0.151832 | 0.500000 | 0.232932 |
| `target_visible_in_support` | test 401-500 | 0.555556 | 0.057692 | 0.500000 | 0.103448 |
| `support_detected_same_track` | validation 301-400 | 0.859485 | 0.036765 | 1.000000 | 0.070922 |
| `support_detected_same_track` | test 401-500 | 0.420354 | 0.000000 | 0.000000 | 0.000000 |
| `support_relevant` | validation 301-400 | 0.836390 | 0.637255 | 0.822785 | 0.718232 |
| `support_relevant` | test 401-500 | 0.703797 | 0.379518 | 0.954545 | 0.543103 |

### Oracle Promotion Ablation

| Feature Set | Selected Threshold | Guard Pass | Validation F1 | Test Mean F1 | Test Mean Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_old16` | 0.80 | 0 | 0.288462 | 0.595239 | 0.761905 |
| `B_old16_temporal_count` | 0.80 | 0 | 0.277228 | 0.288135 | 0.500000 |
| `C_plus_oracle_local_valid` | 0.50 | 1 | 1.000000 | 1.000000 | 1.000000 |
| `D_plus_oracle_view_relevance` | 0.50 | 1 | 0.564103 | 0.750000 | 1.000000 |
| `E_plus_oracle_same_track_support` | 0.80 | 0 | 0.219895 | 0.222222 | 0.500000 |
| `F_plus_all_oracles` | 0.50 | 1 | 0.993865 | 1.000000 | 1.000000 |

## Interpretation

The oracle ablation confirms the root issue: the promotion label is primarily a
local-proposal validity problem. Adding oracle `local_valid` makes the
promotion task perfect across validation and test. Oracle view relevance helps,
but it cannot replace local validity because a target being visible in source2
does not prove the local low-confidence box is real. Oracle same-track support
alone is too sparse and fails the threshold guard.

The non-GT probe is only partially positive. Lightweight features can rank
`local_valid` with useful AUC on `301-500`, but the fixed threshold is not
calibrated under the severe prevalence shift. `target_visible_in_support` and
`support_detected_same_track` are not stable enough to use as deployable gates
yet, especially because same-track positives nearly disappear after frame 300.

## Decision

Accepted as a diagnostic. Do not integrate the non-GT predictor into fusion
yet. The next deployable direction should prioritize a local proposal-validity
gate first, then treat view relevance as a second-stage guard. Same-track
support prediction should not be trained as the primary gate until the sampling
protocol yields enough positives in held-out blocks.

## Failed Attempts / Caveats

- CPU-only probe; no Jetson latency measurement is needed because no new
  feature extractor is introduced.
- `support_relevant` includes invalid-local rows with high-confidence support
  evidence, so it is useful as a noise-risk diagnostic rather than a same-track
  target.
- The fixed `0.50` threshold in predictor metrics is only a probe threshold;
  AUC is the more reliable readout for this experiment.
- Test `501-600` has only four promotion positives and zero same-track support
  positives, so same-track metrics there are prevalence-limited.

## Verification

```bash
python -m py_compile scripts/run_m3ot_view_relevance_predictor_probe.py tests/test_m3ot_view_relevance_predictor_probe.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_view_relevance_predictor_probe.py
```

Result:

```text
2 passed
```

## Next Actions

- [ ] Design a deployable local proposal-validity gate with explicit
      prevalence-shift handling.
- [ ] Keep view relevance as a second-stage guard, not as proof that a local
      low-confidence proposal is real.
- [ ] Avoid same-track-support-only promotion until held-out blocks contain
      enough positives to validate it.
