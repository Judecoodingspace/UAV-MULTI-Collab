# exp_20260521_001_gt_track_age_upper_bound

## Purpose

Test whether true M3OT track state can provide stable promote/reject signal
beyond the failed ReID, calibration, budget top-k, and pseudo-temporal paths.

This is an oracle upper-bound experiment: it uses GT `track_id` and GT box IoU
matching to estimate whether real track continuity is worth integrating before
touching the online tracker.

## Hypothesis

If the current bottleneck is missing real association state rather than feature
engineering around noisy ReID, then GT-derived track age should improve the
`old16 + temporal_count` baseline under the same multi-block threshold guard.

Full pass requires:

```text
C validation mean F1 >= B + 0.03
C validation precision drop <= 0.002
C threshold_guard_pass = 1
C test_401_500 F1 >= B
C test_401_500 precision >= B - 0.002
at least one age-only feature best_auc >= 0.65 overall and validation mean
```

Partial pass:

```text
D oracle association passes the same model-level criteria while C fails.
```

Failure:

```text
Both C and D fail, or both remain threshold_guard_pass = 0.
```

## Mermaid

```text
Mermaid/2026-05-21_gt_track_age_upper_bound.mmd
```

## Setup

- Device: CPU feature join and logistic probe. No neural inference is run.
- Dataset: M3OT `1-08` and `2-08` validation pair
- Candidate source: `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- GT A: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- GT B: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Candidate GT match: IoU >= 0.50
- Train: frames `1-200`
- Threshold scan: frames `201-250` and `251-300`
- Validation guard: frames `301-400`
- Test: frames `401-500` and `501-600`
- Precision guard: `0.86`

## Feature Sets

| ID | Features |
| --- | --- |
| A | old 16 |
| B | old 16 + `temporal_count` |
| C | old 16 + `temporal_count` + GT age/visibility/matched flags |
| D | old 16 + `temporal_count` + GT age features + oracle same-track features |

## Command

```bash
python scripts/run_m3ot_gt_track_state_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound \
  --frame-start 1 \
  --frame-end 600 \
  --gt-match-iou 0.50 \
  --precision-guard 0.86
```

## Output

```text
outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/
```

Expected files:

```text
gt_track_candidate_features.csv
gt_match_audit.csv
gt_track_feature_auc.csv
gt_track_logistic_metrics.csv
gt_track_threshold_selection.csv
sample_audit.csv
track_feature_latency.csv
run_metadata.json
```

## Key Metrics

Formal output:

```text
outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/
```

Sample audit:

| Split | Samples | Positive | Positive Rate |
| --- | ---: | ---: | ---: |
| train `1-200` | 884 | 322 | 0.364253 |
| threshold `201-250` | 548 | 368 | 0.671533 |
| threshold `251-300` | 308 | 144 | 0.467532 |
| validation guard `301-400` | 432 | 164 | 0.379630 |
| test `401-500` | 228 | 42 | 0.184211 |
| caveat test `501-600` | 64 | 4 | 0.062500 |

Threshold selection:

| Feature Set | Selected Threshold | Guard Pass |
| --- | ---: | ---: |
| A old16 | 0.80 fallback | 0 |
| B old16 + temporal_count | 0.80 fallback | 0 |
| C old16 + temporal_count + age-only | 0.50 | 1 |
| D C + oracle association | 0.50 | 1 |

Model metrics at selected thresholds:

| Feature Set | Val Mean F1 | Val Mean Precision | Test 401-500 F1 | Test 401-500 Precision |
| --- | ---: | ---: | ---: | ---: |
| B old16 + temporal_count | 0.366783 | 0.904344 | 0.576271 | 1.000000 |
| C age-only | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| D oracle association | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

Single-feature AUC highlights:

| Feature | Overall Best AUC | Validation Best AUC | Test 401-500 Best AUC |
| --- | ---: | ---: | ---: |
| `local_gt_track_age` | 1.000000 | 1.000000 | 1.000000 |
| `local_gt_track_visibility` | 1.000000 | 1.000000 | 1.000000 |
| `local_gt_track_iou` | 1.000000 | 1.000000 | 1.000000 |
| `min_gt_track_age` | 0.958333 | 0.905488 | 0.904762 |
| `both_gt_matched` | 0.958333 | 0.905488 | 0.904762 |
| `same_gt_track_id` | 0.648946 | 0.515244 | 0.523810 |

GT match audit:

| Label | Samples | Local GT Matched | Support GT Matched | Both Matched | Same GT ID |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1420 | 0 | 1108 | 0 | 0 |
| 1 | 1044 | 1044 | 957 | 957 | 311 |

Latency:

| Stage | Samples | Mean ms / candidate | P95 ms / candidate | Max ms / candidate |
| --- | ---: | ---: | ---: | ---: |
| GT track feature join | 2464 | 0.081631 | 0.105945 | 0.151595 |

## Interpretation

The experiment passes as an oracle upper bound, but the mechanism is important:
positive labels are exactly equivalent to having a local GT match at IoU
`>=0.50` in this candidate file. That is why `local_gt_track_age`,
`local_gt_track_visibility`, and `local_gt_track_iou` reach AUC `1.0`, and why C
can achieve perfect validation/test metrics.

This should not be interpreted as a deployable GT-age feature. It means the
current promote/reject label is dominated by local proposal validity: whether
the local candidate is a real tracked target. The useful next deployable
direction is therefore a local proposal-quality / track-confirmation proxy,
not more ReID smoothing.

`same_gt_track_id` itself is weak on the held-out blocks, especially validation
and test, so true cross-UAV identity agreement is not the winning signal in
this upper bound. The decisive signal is local target validity.

## Decision

Accepted as a passed oracle diagnostic.

Do not integrate GT features. Use this result to prioritize a deployable
proposal-quality risk proxy that approximates local GT validity under the
Jetson latency guard.

Meaning if passed:

```text
The bottleneck is not only ReID embedding quality. A strong local target-validity
signal would make the promotion calibrator stable under the multi-block guard.
```

Meaning if failed:

```text
Even true track state would not solve the candidate-level promotion split, so
the next step would need to redefine candidates or labels rather than add
feature proxies.
```

Actual outcome: passed, with the caveat that it exposes an oracle local-validity
label shortcut.

## Verification

```bash
python -m py_compile scripts/run_m3ot_gt_track_state_probe.py tests/test_m3ot_gt_track_state_probe.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_gt_track_state_probe.py
```

Result:

```text
3 passed
```

Smoke:

```bash
python scripts/run_m3ot_gt_track_state_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound_smoke_301_330 \
  --frame-start 301 \
  --frame-end 330 \
  --train-frames 301 310 \
  --threshold-blocks 311 315 316 320 \
  --validation-guard 321 325 \
  --test-blocks 326 330
```

Formal:

```bash
python scripts/run_m3ot_gt_track_state_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound \
  --frame-start 1 \
  --frame-end 600 \
  --gt-match-iou 0.50 \
  --precision-guard 0.86
```
