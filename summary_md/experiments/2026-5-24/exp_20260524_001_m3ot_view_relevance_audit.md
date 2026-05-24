# exp_20260524_001_m3ot_view_relevance_audit

## Purpose

Verify the previously implicit assumption:

```text
synchronized source2 frames can reliably provide relevant evidence for source1
promotion candidates.
```

This experiment separates view relevance into frame-level shared semantics,
target-level support visibility, and proposal-level same-track support.

## Hypothesis

If synchronized M3OT `1/rgb` and `2/rgb` views are reliably relevant for the
current promotion task, then:

- most target-view tracks should also be visible in the support view;
- valid local proposals should often have same-track support proposals;
- high-confidence support proposals should have low noise relative to the
  current local target.

## Setup

- Target/T-UAV: `data/M3OT/1/rgb/val/1-08`
- Support/S-UAV: `data/M3OT/2/rgb/val/2-08`
- Candidate CSV:
  `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- Target GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Support GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Frame range: `1-600`
- Proposal-to-GT match: IoU `>=0.50`
- High-confidence support threshold: `support_score >= 0.50`
- Device: CPU audit only; no neural inference

## Definitions

- `frame_shared_track_ratio_target`:
  `|tracks_target(frame) ∩ tracks_support(frame)| / |tracks_target(frame)|`
- `target_visible_in_support_rate`:
  for local-valid proposals, fraction whose GT track exists in support GT in
  the same frame.
- `support_detected_same_track_rate`:
  for local-valid proposals, fraction whose selected support proposal matches
  the same GT track.
- `support_noise_rate`:
  among high-confidence support rows, fraction whose selected support proposal
  does not correspond to the current local target.
- `support_relevant` 2x2 audit:
  for local-valid proposals this means same-track support; for invalid local
  proposals this means high-confidence GT-matched support evidence exists and
  can act as false support.

## Command

```bash
python scripts/run_m3ot_view_relevance_audit.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --target-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --support-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit \
  --frame-start 1 \
  --frame-end 600 \
  --gt-match-iou 0.50 \
  --support-high-conf 0.50
```

## Output

```text
outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/
```

Files:

```text
frame_relevance_summary.csv
target_relevance_summary.csv
proposal_support_relevance.csv
view_relevance_by_block.csv
support_noise_summary.csv
run_metadata.json
```

## Key Metrics

Overall frame-level relevance:

| Metric | Value |
| --- | ---: |
| frames | 600 |
| frames with shared tracks | 551 |
| frame shared track ratio mean | 0.708228 |
| frame shared track ratio p10 | 0.333333 |
| frame shared track ratio p50 | 0.700000 |
| frame shared track ratio p90 | 1.000000 |
| mean shared tracks per frame | 7.550000 |

Overall proposal-level relevance:

| Metric | Value |
| --- | ---: |
| candidate rows | 2464 |
| local-valid rows | 1044 |
| target visible in support rate | 0.781609 |
| support detected same-track rate | 0.297893 |
| local valid but no selected same-track support rate | 0.702107 |
| support noise rate | 0.866562 |
| false local with support evidence rate | 0.780282 |

Requested 2x2 audit:

| local_valid | support_relevant | Count |
| ---: | ---: | ---: |
| 1 | 1 | 311 |
| 1 | 0 | 733 |
| 0 | 1 | 635 |
| 0 | 0 | 785 |

Block drift:

| Split | Frame Shared Ratio Mean | Target Visible Rate | Same-Track Support Rate | Support Noise Rate |
| --- | ---: | ---: | ---: | ---: |
| 1-200 | 0.950133 | 0.937888 | 0.360248 | 0.831551 |
| 201-250 | 0.940568 | 0.864130 | 0.377717 | 0.731629 |
| 251-300 | 0.827366 | 0.861111 | 0.340278 | 0.882759 |
| 301-400 | 0.574507 | 0.353659 | 0.030488 | 0.982533 |
| 401-500 | 0.629296 | 0.285714 | 0.047619 | 0.987421 |
| 501-600 | 0.261333 | 0.500000 | 0.000000 | 1.000000 |

Support high-confidence noise:

| Split | High-Conf Support Rows | Noise Rows | Noise Rate |
| --- | ---: | ---: | ---: |
| overall | 1274 | 1104 | 0.866562 |
| 301-400 | 229 | 225 | 0.982533 |
| 401-500 | 159 | 157 | 0.987421 |
| 501-600 | 54 | 54 | 1.000000 |

## Interpretation

The strong assumption is false at proposal level.

Frame-level semantic overlap exists: the overall target-side shared-track ratio
mean is `0.708228`, and `551/600` frames have at least one shared GT track.
However, this does not transfer to selected support evidence for promotion
candidates. Only `311/1044` local-valid rows have selected same-track support
(`support_detected_same_track_rate=0.297893`), and the rate collapses to
`0.030488` on `301-400`, `0.047619` on `401-500`, and `0` on `501-600`.

The support view is therefore not automatically useful. High-confidence support
rows are mostly noisy relative to the current local target:
`support_noise_rate=0.866562` overall and above `0.98` on the main held-out
blocks.

This explains why previous ReID/calibrator/temporal experiments were unstable:
they implicitly treated source2 as a relevant evidence source, while selected
support proposals were often unrelated to the current local candidate.

## Decision

Reject the implicit assumption:

```text
synchronized source2 necessarily provides relevant support evidence for source1.
```

Add a mandatory view-relevance layer before any future cross-UAV promotion or
feature fusion experiment.

The corrected pipeline should be:

```text
local proposal validity
-> source/view relevance
-> proposal-level same-track support
-> fusion or promotion
-> communication scheduling
```

## Verification

```bash
python -m py_compile scripts/run_m3ot_view_relevance_audit.py tests/test_m3ot_view_relevance_audit.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_view_relevance_audit.py
```

Result:

```text
2 passed
```

## Next Actions

- [ ] Build a deployable view-relevance predictor using local/support frame or
      ROI features.
- [ ] Re-run promotion calibration only after filtering by local validity and
      view relevance.
- [ ] Report source2 as a candidate support view, not as guaranteed support.
