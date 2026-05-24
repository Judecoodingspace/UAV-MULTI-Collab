# exp_20260419_004_backend_fusion_visdrone_tuned_formal_n100

## Purpose

Re-run the formal VisDrone n=100 matrix using the tuned B3 backend thresholds
selected from the threshold sweep, and verify whether the balanced improvement
holds in a clean end-to-end run.

## Setup

- Script: `scripts/run_backend_review_experiment.py`
- Device: `cuda:0` (Jetson Orin NX)
- Weights: `weights/best.pt`
- Dataset: `data/visdrone_det_yolo`
- Split: `val`
- GT / pred / target class: `3` (`car`)
- Scenarios:
  - `clean`
  - `blur_heavy`
  - `dark_heavy`
  - `downscale_0.25`
  - `fog`
  - `occlusion`
  - `mixed`
- Images per scenario: `100`
- Runs per scenario: `1`
- Split-feature actions: skipped with `--skip-split`

Tuned B3 parameters:

```text
cluster_iou_thres=0.30
center_dist_diag_factor=0.30
review_multi_source_score_thres=0.80
review_min_support_sources=2
support_bonus_per_extra_source=0.05
augment_conflict_iou_thres=0.40
```

## Output

```text
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/
```

Per-scenario files (all 7 scenarios complete):

- `candidate_detail.csv`
- `backend_review_detail.csv`
- `scale_aware_gt.csv`
- `cost_quality_summary.csv`
- `task_winner_map.csv`

Aggregated files:

```text
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/summary_by_scenario_action.csv
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv
```

## B3 Tuned vs B0

| Scenario | Delta Precision | Delta Recall | Delta F1 | Delta Small Recall | Delta Latency ms | Delta Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | -0.001665 | +0.018218 | +0.008930 | +0.018182 | +12.860027 | +4172.770000 |
| blur_heavy | -0.018433 | +0.017207 | +0.000208 | +0.017045 | +20.666385 | +7323.270000 |
| dark_heavy | -0.005779 | +0.014170 | +0.005533 | +0.015909 | +11.311557 | +3847.120000 |
| downscale_0.25 | +0.000292 | +0.028340 | +0.018251 | +0.031818 | +12.002197 | +4461.350000 |
| fog | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +3.100595 | +249.560000 |
| occlusion | +0.002565 | +0.046559 | +0.026645 | +0.042046 | +11.888440 | +3717.830000 |
| mixed | +0.001477 | +0.020243 | +0.009945 | +0.020454 | +13.163979 | +4581.400000 |

Non-fog mean (6 scenarios):

- delta precision: `-0.003590`
- delta recall: `+0.024123`
- delta F1: `+0.011585`
- delta small recall: `+0.024242`
- delta latency: `+13.648764 ms`
- delta payload: `+4683.956667 bytes`

## Interpretation

The formal rerun confirms the tuned B3 behavior:

- it keeps recall and small-object recall gains over B0 in all non-fog
  scenarios
- precision is now near B0 (small average drop)
- F1 is improved over B0 in all non-fog scenarios
- the cost tradeoff remains increased latency and metadata payload

## Decision

Use tuned B3 as the default backend augmentation setting for balanced-quality
experiments. Keep the original B3 default thresholds only as a legacy reference
for recall-first comparisons.
