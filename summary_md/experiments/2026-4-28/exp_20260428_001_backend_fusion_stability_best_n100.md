# exp_20260419_001_backend_fusion_stability_best_n100

## Purpose

Test whether the recall / small-object recall gains observed in the CUDA smoke
for backend semantic fusion remain stable across multiple degradation scenarios.

## Hypothesis

`B2 proposal_rich_backend_review` and/or `B3 proposal_rich_backend_augment`
should improve recall over `B0 bbox_only_post_nms` under degraded observations,
especially in `mixed`, `occlusion`, `dark_heavy`, and `downscale_0.25`.

## Setup

- Device: Jetson Orin NX
- Runtime device: `cuda:0`
- Weights: `weights/best.pt`
- Weight class map: VisDrone-style, `car=3`
- Dataset: `data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0`
- GT class: `0` (`car` in task_3 labels)
- Pred / target class: `3` (`car` in `weights/best.pt`)
- Requested max images per scenario: `100`
- Effective images per scenario: `6` because the current task_3 train split only
  contains 6 image/label pairs
- Runs: `1`
- Split-feature actions: skipped with `--skip-split`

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
  --image-dir "data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0/images/train" \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/20260419_stability_best_n100/<scenario> \
  --device cuda:0 \
  --degradation-scenario <scenario> \
  --gt-yolo-dir "data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0" \
  --gt-split train \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images 100 \
  --runs 1 \
  --skip-split
```

## Output

```text
outputs/backend_review/20260419_stability_best_n100/
```

## Key Metrics

Output root:

```text
outputs/backend_review/20260419_stability_best_n100/
```

Each scenario completed successfully on `cuda:0` with 6 effective images.

| Scenario | Action | F1 | Recall | Small Recall | Payload Bytes | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean | B0 | 0.884848 | 0.839080 | 0.841463 | 1668.5 | 41.486 |
| clean | B2 | 0.875740 | 0.850575 | 0.853659 | 5218.7 | 48.910 |
| clean | B3 | 0.904762 | 0.873563 | 0.878049 | 5218.7 | 49.106 |
| blur_heavy | B0 | 0.915254 | 0.931034 | 0.939024 | 1902.3 | 83.010 |
| blur_heavy | B2 | 0.916201 | 0.942529 | 0.951220 | 5907.8 | 91.784 |
| blur_heavy | B3 | 0.916201 | 0.942529 | 0.951220 | 5907.8 | 92.018 |
| dark_heavy | B0 | 0.850299 | 0.816092 | 0.829268 | 1718.0 | 42.343 |
| dark_heavy | B2 | 0.870588 | 0.850575 | 0.853659 | 5272.8 | 49.489 |
| dark_heavy | B3 | 0.870588 | 0.850575 | 0.865854 | 5272.8 | 49.700 |
| downscale_0.25 | B0 | 0.845238 | 0.816092 | 0.829268 | 1735.5 | 40.306 |
| downscale_0.25 | B2 | 0.809249 | 0.804598 | 0.817073 | 5807.2 | 46.803 |
| downscale_0.25 | B3 | 0.827586 | 0.827586 | 0.841463 | 5807.2 | 47.042 |
| fog | B0 | 0.000000 | 0.000000 | 0.000000 | 101.0 | 75.367 |
| fog | B2 | 0.000000 | 0.000000 | 0.000000 | 303.0 | 77.618 |
| fog | B3 | 0.000000 | 0.000000 | 0.000000 | 303.0 | 77.618 |
| occlusion | B0 | 0.819876 | 0.758621 | 0.768293 | 1586.7 | 40.533 |
| occlusion | B2 | 0.857143 | 0.827586 | 0.841463 | 4908.3 | 45.295 |
| occlusion | B3 | 0.863905 | 0.839080 | 0.853659 | 4908.3 | 45.596 |
| mixed | B0 | 0.872093 | 0.862069 | 0.865854 | 1809.3 | 41.266 |
| mixed | B2 | 0.868571 | 0.873563 | 0.878049 | 5199.2 | 47.773 |
| mixed | B3 | 0.878613 | 0.873563 | 0.878049 | 5199.2 | 48.101 |

## Deltas vs B0

| Scenario | Action | Delta F1 | Delta Recall | Delta Small Recall | Delta Latency ms | Delta Payload Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean | B2 | -0.009108 | +0.011495 | +0.012196 | +7.424 | +3550.2 |
| clean | B3 | +0.019914 | +0.034483 | +0.036586 | +7.620 | +3550.2 |
| blur_heavy | B2 | +0.000947 | +0.011495 | +0.012196 | +8.773 | +4005.5 |
| blur_heavy | B3 | +0.000947 | +0.011495 | +0.012196 | +9.008 | +4005.5 |
| dark_heavy | B2 | +0.020289 | +0.034483 | +0.024391 | +7.146 | +3554.8 |
| dark_heavy | B3 | +0.020289 | +0.034483 | +0.036586 | +7.357 | +3554.8 |
| downscale_0.25 | B2 | -0.035989 | -0.011494 | -0.012195 | +6.497 | +4071.7 |
| downscale_0.25 | B3 | -0.017652 | +0.011494 | +0.012195 | +6.736 | +4071.7 |
| fog | B2 | +0.000000 | +0.000000 | +0.000000 | +2.252 | +202.0 |
| fog | B3 | +0.000000 | +0.000000 | +0.000000 | +2.251 | +202.0 |
| occlusion | B2 | +0.037267 | +0.068965 | +0.073170 | +4.762 | +3321.7 |
| occlusion | B3 | +0.044029 | +0.080459 | +0.085366 | +5.064 | +3321.7 |
| mixed | B2 | -0.003522 | +0.011494 | +0.012195 | +6.507 | +3389.8 |
| mixed | B3 | +0.006520 | +0.011494 | +0.012195 | +6.835 | +3389.8 |

## Interpretation

The improvement signal is present but not universally stable.

Confirmed on this small 6-image split:

- `B1 proposal_rich_low_conf` alone does not improve quality over `B0`; the
  quality gain comes from backend multi-source fusion, not simply lowering the
  confidence threshold.
- `B3 backend_augment` is the more stable practical strategy. It improves recall
  or small recall over `B0` in all non-fog scenarios and improves F1 in
  `clean`, `blur_heavy`, `dark_heavy`, `occlusion`, and `mixed`.
- `B2 backend_review` is more aggressive. It improves recall in most non-fog
  scenarios, but can reduce F1 in `clean`, `downscale_0.25`, and `mixed`.
- `occlusion` is the strongest positive case: `B3` improves F1 by `+0.044029`,
  recall by `+0.080459`, and small recall by `+0.085366`.
- `downscale_0.25` is a weak/negative case for F1. `B3` slightly improves recall
  and small recall but lowers F1, suggesting additional false positives or lower
  localization quality.
- `fog` produces no detections for all strategies in this setup; backend fusion
  cannot recover targets when all sources provide no useful proposals.

Cost:

- Backend fusion usually adds about `+4.8` to `+9.0 ms` latency on `cuda:0`.
- Backend fusion usually adds about `+3.3 KB` to `+4.1 KB` metadata payload.

Main conclusion for now:

> The recall / small-object recall gain is repeatable across several degradation
> scenarios, especially occlusion and darkening, but the current dataset is too
> small for a paper-level stability claim. `B3` is the safer mainline than `B2`.

## Failed Attempts / Caveats

- CPU smoke is not a formal timing baseline.
- If a run is executed inside the restricted Codex sandbox without GPU device
  nodes, CUDA may fail with `NvRmMemInitNvmap failed`.

## Decision

Pending broader validation. Use `B3 proposal_rich_backend_augment` as the
primary candidate for the next larger-data experiment, and keep `B2` as a
recall-first reference.

## Next Actions

- [x] Run all 7 degradation scenarios on `cuda:0`.
- [x] Aggregate `cost_quality_summary.csv` and `scale_aware_gt.csv`.
- [x] Decide whether `B2` or `B3` is the stronger mainline strategy for the
      next run.
- [ ] Repeat on a larger image set. Current task_3 train split only has 6
      images, despite `--max-images 100`.
- [ ] Investigate why `fog` yields no detections and whether the fog severity is
      too strong for this detector.
