# exp_20260419_002_backend_fusion_visdrone_best_n100

## Purpose

Validate the backend semantic fusion trend on a larger image set using the
VisDrone val split instead of the 6-image task_3 subset.

## Hypothesis

`B3 proposal_rich_backend_augment` should provide a more stable recall gain than
`B2 proposal_rich_backend_review`, but may trade precision for recall because it
adds multi-source supported proposals to the base result.

## Setup

- Device: Jetson Orin NX
- Runtime device: `cuda:0`
- Weights: `weights/best.pt`
- Weight class map: VisDrone-style, `car=3`
- Dataset: `data/visdrone_det_yolo`
- Split: `val`
- GT class: `3` (`car`)
- Pred / target class: `3` (`car`)
- Requested max images per scenario: `100`
- Runs: `1`
- Split-feature actions: skipped with `--skip-split`

## Dataset Preparation

The original VisDrone val set was converted/exposed through:

```bash
python scripts/convert_visdrone_det_to_yolo.py \
  --source-dir data/VisDrone2019-DET-val \
  --output-root data/visdrone_det_yolo \
  --split val \
  --image-mode symlink \
  --overwrite
```

Result:

- images: `548`
- labels: `548`
- boxes: `38759`
- ignored rows: `1410`

## Scenarios

- `clean`
- `blur_heavy`
- `dark_heavy`
- `downscale_0.25`
- `fog`
- `occlusion`
- `mixed`

## Command Template

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/visdrone_det_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/20260419_visdrone_stability_best_n100/<scenario> \
  --device cuda:0 \
  --degradation-scenario <scenario> \
  --gt-yolo-dir data/visdrone_det_yolo \
  --gt-split val \
  --gt-category-id 3 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images 100 \
  --runs 1 \
  --skip-split
```

## Output

```text
outputs/backend_review/20260419_visdrone_stability_best_n100/
```

## Key Metrics

All 7 scenarios completed on `cuda:0` with 100 images each.

Aggregated CSVs:

```text
outputs/backend_review/20260419_visdrone_stability_best_n100/_analysis/summary_by_scenario_action.csv
outputs/backend_review/20260419_visdrone_stability_best_n100/_analysis/delta_vs_b0.csv
```

### Summary

| Scenario | Action | F1 | Precision | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | B0 | 0.783386 | 0.815098 | 0.754049 | 0.735227 | 42.884 | 1211.1 |
| clean | B3 | 0.751161 | 0.693825 | 0.818826 | 0.806818 | 54.575 | 5383.9 |
| blur_heavy | B0 | 0.541820 | 0.564074 | 0.521255 | 0.475000 | 89.004 | 1208.5 |
| blur_heavy | B3 | 0.456987 | 0.371284 | 0.594130 | 0.553409 | 108.717 | 8531.7 |
| dark_heavy | B0 | 0.768730 | 0.829040 | 0.716599 | 0.694318 | 46.054 | 1137.5 |
| dark_heavy | B3 | 0.742308 | 0.706960 | 0.781377 | 0.763636 | 57.198 | 4984.7 |
| downscale_0.25 | B0 | 0.680162 | 0.793522 | 0.595142 | 0.559091 | 42.292 | 998.6 |
| downscale_0.25 | B3 | 0.656130 | 0.622727 | 0.693320 | 0.667045 | 53.830 | 5460.0 |
| fog | B0 | 0.004032 | 0.500000 | 0.002024 | 0.000000 | 80.542 | 105.5 |
| fog | B3 | 0.008024 | 0.444444 | 0.004049 | 0.002273 | 84.177 | 355.1 |
| occlusion | B0 | 0.758324 | 0.807780 | 0.714575 | 0.701136 | 44.940 | 1161.5 |
| occlusion | B3 | 0.744011 | 0.694128 | 0.801619 | 0.789773 | 55.910 | 4879.3 |
| mixed | B0 | 0.710208 | 0.680259 | 0.742915 | 0.721591 | 46.996 | 1414.3 |
| mixed | B3 | 0.681053 | 0.593679 | 0.798583 | 0.782955 | 60.686 | 5995.7 |

### B3 Delta vs B0

| Scenario | Delta F1 | Delta Precision | Delta Recall | Delta Small Recall | Delta Latency ms | Delta Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | -0.032225 | -0.121273 | +0.064777 | +0.071591 | +11.691 | +4172.8 |
| blur_heavy | -0.084833 | -0.192790 | +0.072875 | +0.078409 | +19.712 | +7323.3 |
| dark_heavy | -0.026422 | -0.122080 | +0.064778 | +0.069318 | +11.145 | +3847.1 |
| downscale_0.25 | -0.024032 | -0.170795 | +0.098178 | +0.107954 | +11.538 | +4461.3 |
| fog | +0.003992 | -0.055556 | +0.002025 | +0.002273 | +3.635 | +249.6 |
| occlusion | -0.014313 | -0.113652 | +0.087044 | +0.088637 | +10.970 | +3717.8 |
| mixed | -0.029155 | -0.086580 | +0.055668 | +0.061364 | +13.689 | +4581.4 |

## Interpretation

The larger VisDrone n=100 validation changes the interpretation compared with
the 6-image task_3 check.

Confirmed:

- `B3 proposal_rich_backend_augment` consistently increases recall and
  small-object recall over `B0` in every scenario.
- The recall gain is not free: precision drops in every scenario.
- Because precision drops substantially, `B3` lowers F1 in every non-fog
  scenario, even when recall improves.
- `B2 proposal_rich_backend_review` is generally worse than `B3`: it is more
  aggressive and suffers larger false-positive pressure.
- `B1 proposal_rich_low_conf` still does not change F1/recall relative to `B0`;
  it mainly improves AP50 in some scenarios by exposing lower-scored candidates,
  but the final count metrics remain unchanged at the default score threshold.

The main stable conclusion is now narrower:

> Backend augmentation is a recall-oriented mechanism. It reliably recovers more
> targets, including small targets, but the current fusion thresholds introduce
> enough false positives that F1 decreases on the larger VisDrone validation.

This means the current `B3` is useful for `recall-first` or rescue/review
settings, but it is not yet a balanced winner. The next technical target should
be improving precision while preserving the recall gain.

## Failed Attempts / Caveats

- The previous task_3 matrix requested 100 images but only had 6 effective
  images. This experiment uses VisDrone val to avoid that limitation.

## Decision

Use `B3` as the main recall-first candidate, but do not claim that backend
fusion improves balanced detection quality yet.

Before presenting this as a balanced improvement, tune the backend augment
criteria:

- raise `review_multi_source_score_thres`
- raise `review_min_support_sources` if adding more virtual/real UAV views
- adjust `cluster_iou_thres` / `center_dist_diag_factor`
- increase `augment_conflict_iou_thres` only if base detections are being
  under-merged
- consider a stricter final score threshold for augmented boxes

## Next Actions

- [x] Run all 7 degradation scenarios on `cuda:0`.
- [x] Aggregate `cost_quality_summary.csv` and `scale_aware_gt.csv`.
- [x] Decide whether the `B3` improvement remains stable at n=100.
- [ ] Run a threshold sweep for `B3` to reduce false positives.
- [ ] Report recall-first and balanced metrics separately.
