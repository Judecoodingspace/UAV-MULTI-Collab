# exp_20260520_005_temporal_feature_probe

## Purpose

Test whether pseudo-tracklet temporal features provide stable incremental
promotion signal beyond `temporal_count`, and avoid the label-shift failure from
selecting thresholds only on frames `201-250`.

## Research Question

Do pseudo-tracklet features improve candidate-level calibration enough to beat
the old feature baseline under multi-block precision guards?

## Hypothesis

If local/support proposal continuity contains real signal, then at least one
new temporal feature should beat `local_aspect` by a useful margin, and the
expanded Logistic model should improve validation mean F1 without losing
precision.

## Minimal Test

Generate labeled candidate samples for three pseudo-track IoU settings:

```text
pseudo_track_iou = 0.30, 0.50, 0.70
```

Then run one offline probe per IoU setting with:

```text
train:                  1-200
threshold blocks:       201-250, 251-300
validation guard:       301-400
test:                   401-500, 501-600
```

Threshold selection uses the conservative rule:

- scan candidate thresholds on both `201-250` and `251-300`
- require each threshold to satisfy the precision guard on both blocks and on
  `301-400`
- if no threshold passes, fall back to `p0.80`

## Mermaid Flow

```mermaid
flowchart TD
  A[Threshold instability after exp_003/004] --> B[Hypothesis: pseudo-tracklet continuity adds stable signal]
  B --> C[Generate IoU 0.30/0.50/0.70 candidate samples]
  C --> D[Feature AUC + window span diagnostics]
  D --> E[Logistic A/B/C controls with multi-block threshold guard]
  E --> F{Pass feature and Logistic criteria?}
  F -->|yes| G[Use temporal model in next fusion validation]
  F -->|no| H[Record negative/unstable temporal result]
  G --> I[Update experiment card]
  H --> I
```

## Added Features

The candidate sampler now emits:

```text
local_tracklet_age
support_visibility
tracklet_score_window_std
reid_similarity_window_mean
window_actual_span_frames
local_window_actual_span_frames
support_window_actual_span_frames
local_score_delta_rel
support_score_delta_rel
reid_similarity_delta_rel
```

Relative deltas use:

```text
delta_rel = (current - previous) / max(abs(previous), 1e-6)
```

## Logistic Controls

| Set | Features | Purpose |
| --- | --- | --- |
| A | `old16` | Old baseline without `temporal_count` |
| B | `old16 + temporal_count` | Measure the known strong temporal-count signal |
| C | `old16 + temporal_count + pseudo_temporal` | Test incremental pseudo-tracklet features |

## Success Criteria

Feature-level pass:

- at least one pseudo-temporal feature has `best_auc >= 0.65`
- and either:
  - overall `best_auc >= local_aspect_auc + 0.03`
  - or validation-block mean `best_auc >= local_aspect` validation-block mean
    `+0.03`

Logistic-level pass:

- C model validation mean F1 improves by at least `+0.03` over A
- precision drop is `<= 0.002`

If feature AUC improves but Logistic does not, the experiment does not pass.

## Code Change

Updated:

```text
scripts/train_m3ot_promotion_calibrator.py
```

New sampler/training flag:

```text
--include-pseudo-temporal-features
```

The flag appends the new probe columns while preserving legacy calibrator
feature behavior by default.

Added:

```text
scripts/run_m3ot_temporal_feature_probe.py
```

The probe writes:

```text
sample_audit.csv
window_span_diagnostics.csv
feature_auc.csv
temporal_count_correlations.csv
logistic_feature_set_metrics.csv
success_criteria.csv
run_metadata.json
```

## Formal Commands

Generate candidate samples on Jetson CUDA:

```bash
for iou in 0.30 0.50 0.70; do
  case "$iou" in
    0.30) tag=iou030 ;;
    0.50) tag=iou050 ;;
    0.70) tag=iou070 ;;
  esac
  env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
  python scripts/train_m3ot_promotion_calibrator.py \
    --source-a-id m3ot_1_rgb \
    --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
    --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
    --source-b-id m3ot_2_rgb \
    --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
    --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
    --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
    --output-dir outputs/m3ot_reid/exp_20260520_005_temporal_samples_${tag}_1_600_cuda \
    --frame-start 1 \
    --frame-end 600 \
    --layer 15 \
    --roi-size 8 \
    --samples-only \
    --include-pseudo-temporal-features \
    --device cuda:0 \
    --temporal-track-iou-thres "$iou"
done
```

Run the offline probe:

```bash
python scripts/run_m3ot_temporal_feature_probe.py \
  --input-set iou0.30 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --input-set iou0.50 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou050_1_600_cuda/calibrator_samples.csv \
  --input-set iou0.70 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou070_1_600_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-guard 301 400 \
  --test-blocks 401 500 501 600 \
  --thresholds 0.50 0.60 0.70 0.80 0.90 \
  --precision-guard 0.86
```

## Verification

Syntax:

```bash
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_temporal_feature_probe.py
```

CPU wiring smoke:

```text
outputs/m3ot_reid/exp_20260520_005_smoke_iou030_301_302/
outputs/m3ot_reid/exp_20260520_005_probe_smoke/
```

The CPU smoke generated `16` candidate rows and verified that the probe writes
all expected output files. It is not a formal performance result.

Formal CUDA sample generation completed:

| IoU | Samples | Positive | Negative | Output |
| ---: | ---: | ---: | ---: | --- |
| 0.30 | 2464 | 1044 | 1420 | `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/` |
| 0.50 | 2464 | 1044 | 1420 | `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou050_1_600_cuda/` |
| 0.70 | 2464 | 1044 | 1420 | `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou070_1_600_cuda/` |

Probe output:

```text
outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe/
```

## Key Metrics

Sample audit confirms the original label-shift concern:

| Split | Samples | Positive Rate |
| --- | ---: | ---: |
| train `1-200` | 884 | 0.364253 |
| threshold `201-250` | 548 | 0.671533 |
| threshold `251-300` | 308 | 0.467532 |
| validation guard `301-400` | 432 | 0.379630 |
| test `401-500` | 228 | 0.184211 |
| test `501-600` | 64 | 0.062500 |

Best feature-level AUCs:

| IoU | Best Pseudo-Temporal Feature | Best Pseudo AUC | `local_aspect` AUC | Feature Pass |
| ---: | --- | ---: | ---: | ---: |
| 0.30 | `reid_similarity_window_mean` | 0.644787 | 0.726299 | 0 |
| 0.50 | `reid_similarity_window_mean` | 0.640349 | 0.726299 | 0 |
| 0.70 | `reid_similarity_window_mean` | 0.633059 | 0.726299 | 0 |

Logistic success table:

| IoU | Selected Threshold | Threshold Guard Pass | Validation F1 Gain C vs A | Precision Drop | Logistic Pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.80 | 0 | +0.184941 | -0.023605 | 1 |
| 0.50 | 0.80 | 0 | +0.138926 | -0.107150 | 1 |
| 0.70 | 0.80 | 0 | +0.081974 | -0.068531 | 1 |

`window_actual_span_frames` stayed within the intended short window:

| IoU | Split | Median | P90 | Max |
| ---: | --- | ---: | ---: | ---: |
| 0.30 | validation `301-400` | 2 | 5 | 5 |
| 0.50 | validation `301-400` | 1 | 3 | 5 |
| 0.70 | validation `301-400` | 0 | 1 | 3 |
| 0.30 | test `401-500` | 2 | 5 | 5 |
| 0.50 | test `401-500` | 1 | 3 | 5 |
| 0.70 | test `401-500` | 0 | 1 | 3 |

Representative correlations with `temporal_count`:

| IoU | Feature | Pearson | Spearman |
| ---: | --- | ---: | ---: |
| 0.30 | `local_tracklet_age` | 0.490208 | 0.443117 |
| 0.50 | `local_tracklet_age` | 0.517189 | 0.481362 |
| 0.70 | `local_tracklet_age` | 0.518261 | 0.531250 |
| 0.30 | `reid_similarity_window_mean` | 0.166961 | 0.213834 |
| 0.50 | `reid_similarity_window_mean` | 0.134537 | 0.176730 |
| 0.70 | `reid_similarity_window_mean` | 0.107405 | 0.150815 |

## Interpretation

The upgraded threshold protocol worked as a guard: no pseudo-temporal C model
found a threshold satisfying all precision blocks, so all three fell back to
`p0.80`. The single-block threshold-selection problem is now exposed instead of
hidden.

The pseudo-temporal features do not pass the feature-level criterion. The best
new feature, `reid_similarity_window_mean`, reaches only `0.644787` at IoU
`0.30`, below the `0.65` floor and far below `local_aspect=0.726299`.

The Logistic C model improves validation mean F1 over A under the configured
relative criterion, but because threshold guard pass is `0` for all IoUs and
feature-level pass is also `0`, this is not stable enough for a final temporal
feature claim.

## Current Status

Implementation, CUDA sample generation, and offline probe are complete.

## Failed Attempts / Caveats

- CPU smoke emitted Jetson device-node warnings from NVIDIA libraries inside
  the restricted sandbox, but completed.
- Formal candidate generation ran outside the restricted sandbox with `cuda:0`.
- Window-span diagnostics must be interpreted carefully: if p90 span exceeds
  `15` frames, `window=5` no longer represents short-term stability in sparse
  candidate blocks.

## Decision

Do not promote these pseudo-temporal features as the next final calibrator yet.
They are useful diagnostics and improve the Logistic control, but they fail the
standalone feature-level criterion and do not pass the multi-block threshold
guard.

## Next Actions

- [x] Run the three formal CUDA candidate-generation commands.
- [x] Run the offline probe.
- [x] Update this card with IoU sensitivity, window-span diagnostics, and
      Logistic A/B/C results.
- [ ] Before another final fusion sweep, decide whether to keep the C model as
      a weak ensemble feature or design a stronger temporal-risk proxy.
