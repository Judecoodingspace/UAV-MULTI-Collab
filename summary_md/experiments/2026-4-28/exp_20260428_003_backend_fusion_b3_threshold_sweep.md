# exp_20260419_003_backend_fusion_b3_threshold_sweep

## Purpose

Tune the `B3 proposal_rich_backend_augment` backend thresholds after the
VisDrone n=100 validation showed stable recall gain but excessive precision
loss under the original default thresholds.

## Setup

- Source candidates: `outputs/backend_review/20260419_visdrone_stability_best_n100/`
- Dataset: `data/visdrone_det_yolo`
- Split: `val`
- GT / pred / target car class: `3`
- Evaluation score threshold: `0.25`
- Evaluation IoU threshold: `0.50`
- Scenarios: `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`,
  `fog`, `occlusion`, `mixed`
- Aggregation for threshold selection: non-fog scenarios only

The sweep is offline: it reuses `candidate_detail.csv` and recomputes only the
backend B3 augmentation rows. No YOLO/CUDA inference is rerun.

## Sweep Outputs

```text
outputs/backend_review/20260419_visdrone_b3_threshold_sweep/
outputs/backend_review/20260419_visdrone_b3_threshold_sweep_hi_score/
outputs/backend_review/20260419_visdrone_b3_threshold_sweep_high_score2/
```

Important aggregate files:

```text
outputs/backend_review/20260419_visdrone_b3_threshold_sweep_high_score2/_analysis/aggregate_metrics.csv
outputs/backend_review/20260419_visdrone_b3_threshold_sweep_high_score2/_analysis/scenario_metrics.csv
```

Across the three passes, `204` unique B3 parameter settings were evaluated.

## Main Result

The original B3 default was too permissive:

```text
cluster_iou_thres=0.30
center_dist_diag_factor=0.50
review_multi_source_score_thres=0.15
augment_conflict_iou_thres=0.50
review_min_support_sources=2
```

Recommended balanced B3 setting:

```text
cluster_iou_thres=0.30
center_dist_diag_factor=0.30
review_multi_source_score_thres=0.80
augment_conflict_iou_thres=0.40
review_min_support_sources=2
support_bonus_per_extra_source=0.05
```

Non-fog mean over 6 scenarios:

| Setting | Precision | Recall | F1 | Small Recall | Delta Precision | Delta Recall | Delta F1 | Delta Small Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 baseline | 0.748296 | 0.674089 | 0.707105 | 0.647727 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| B3 original default | 0.613767 | 0.747976 | 0.671942 | 0.727273 | -0.134528 | +0.073887 | -0.035163 | +0.079546 |
| B3 tuned balanced | 0.744705 | 0.698212 | 0.718690 | 0.671969 | -0.003591 | +0.024123 | +0.011585 | +0.024242 |

The tuned setting reduces the original false-positive pressure substantially:

- original B3 added about `+266.0` FP per non-fog scenario on average
- tuned B3 adds about `+13.7` FP per non-fog scenario on average
- tuned B3 still adds about `+23.8` TP per non-fog scenario on average

## Per-Scenario Tuned Deltas

Tuned setting: `score=0.80`, `cluster=0.30`, `center=0.30`,
`conflict=0.40`, `support=2`.

| Scenario | Delta Precision | Delta Recall | Delta F1 | Delta Small Recall |
| --- | ---: | ---: | ---: | ---: |
| clean | -0.001665 | +0.018218 | +0.008930 | +0.018182 |
| blur_heavy | -0.018433 | +0.017207 | +0.000208 | +0.017045 |
| dark_heavy | -0.005779 | +0.014170 | +0.005533 | +0.015909 |
| downscale_0.25 | +0.000292 | +0.028340 | +0.018251 | +0.031818 |
| occlusion | +0.002565 | +0.046559 | +0.026645 | +0.042046 |
| mixed | +0.001477 | +0.020243 | +0.009945 | +0.020454 |

This setting improves F1, recall, and small-object recall in all 6 non-fog
scenarios while nearly recovering B0 precision.

## Secondary Operating Point

If the experiment needs a more recall-leaning setting, use:

```text
cluster_iou_thres=0.50
center_dist_diag_factor=0.30
review_multi_source_score_thres=0.70
augment_conflict_iou_thres=0.40
review_min_support_sources=2
```

Non-fog mean:

- precision delta: `-0.014951`
- recall delta: `+0.033401`
- F1 delta: `+0.011183`
- small recall delta: `+0.034470`

This keeps more recall gain than the balanced `0.80` setting, but precision is
less recovered and F1 does not improve in `blur_heavy`.

## Conclusion

The threshold sweep changes the interpretation of B3:

- original B3 is recall-first but too permissive
- tuned B3 can preserve small-object recall gain while pulling precision close
  to B0
- the current best balanced claim should use the tuned `score=0.80` setting,
  not the original default `score=0.15`

## Next Actions

- [x] Run wide B3 threshold sweep.
- [x] Extend high score thresholds after the first best setting hit the scan
  boundary.
- [x] Identify a balanced tuned B3 setting.
- [ ] Re-run a clean formal matrix with tuned B3 parameters as the named
  strategy.
- [ ] Consider adding a `B4` or `B3_tuned` action id so original and tuned B3
  are both preserved in future CSVs.
