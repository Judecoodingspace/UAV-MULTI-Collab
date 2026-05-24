# exp_20260524_005_spatial_pooling_proposal_quality_probe

## Purpose

Test whether trainable spatial pooling heads on frozen YOLO ROI tensors can
learn the track-confirmed proposal-quality label better than ordinary
mean/max pooling.

## Hypothesis

Preserving ROI spatial structure with GeM, projection, attention, or part-based
attention should improve proposal-quality prediction over the `exp_004`
mean/max logistic probe.

## Setup

- Device: Jetson `cuda:0`
- Weights: `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Dataset: `data/M3OT/1/rgb/val/1-08/img1`
- Labels: `outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv`
- Label config: `match_iou=0.50`, `persistence_window=3`
- Binary rows: `6390`; ambiguous rows excluded: `274`
- Train: `1-200`
- Threshold selection: `201-250`, `251-300`, `301-400`
- Test: `401-500`; stress: `501-600`
- ROI: YOLO layer `15`, `8 x 8`
- Seeds: `7`, `11`, `19`
- Epochs: `20`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/train_m3ot_proposal_quality_head.py \
  --label-csv outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_005_spatial_pooling_proposal_quality_probe \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600 \
  --match-iou 0.50 \
  --persistence-window 3 \
  --layer 15 \
  --roi-size 8 \
  --quality-variants score_only roi_meanmax_logistic gem_quality gem_proj_quality attn_gem_proj_quality part_attn_gem_proj_quality \
  --seeds 7 11 19 \
  --epochs 20 \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-block 301 400 \
  --test-blocks 401 500 501 600
```

## Output

```text
outputs/m3ot_reid/exp_20260524_005_spatial_pooling_proposal_quality_probe/
```

Key files:

- `proposal_quality_roi_cache.pt`
- `proposal_quality_variant_summary.csv`
- `proposal_quality_training_history.csv`
- `proposal_quality_filter_by_block.csv`
- `proposal_quality_threshold_selection.csv`
- `high_conf_fp_reduction.csv`
- `*_quality_head.pt`
- `run_metadata.json`

## Key Metrics

Pass rule: at least `2/3` trainable seeds must pass both `301-400` and
`401-500` with positive retention `>=0.85`, negative reject rate `>=0.30`, and
kept precision `>=0.86`. No variant passed.

| Variant | Pass Seeds | Reject Gain vs MeanMax | Test `401-500` Precision | Stress `501-600` Precision | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| `roi_meanmax_logistic` | 0/1 | 0.000000 | 0.767562 | 0.354348 | fail |
| `gem_quality` | 0/3 | -0.054443 | 0.757390 | 0.348539 | fail |
| `gem_proj_quality` | 0/3 | +0.385290 | 0.802217 | 0.351640 | fail |
| `attn_gem_proj_quality` | 0/3 | +0.371935 | 0.805739 | 0.350974 | fail |
| `part_attn_gem_proj_quality` | 0/3 | +0.410489 | 0.814101 | 0.346579 | fail |

Best-looking seed-level rows still fail. Examples:

| Variant | Seed | Block | AUC | Precision | Retention | Reject |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `part_attn_gem_proj_quality` | 7 | `401-500` | 0.652465 | 0.840491 | 0.737550 | 0.563025 |
| `part_attn_gem_proj_quality` | 19 | `301-400` | 0.616597 | 0.863239 | 0.762319 | 0.515504 |
| `attn_gem_proj_quality` | 19 | `401-500` | 0.695896 | 0.840970 | 0.839838 | 0.504202 |

High-confidence unconfirmed FP reduction improves over mean/max but remains
insufficient and unstable. For example:

| Variant | Seed | `301-400` | `401-500` | `501-600` |
| --- | ---: | ---: | ---: | ---: |
| `roi_meanmax_logistic` | 0 | 0.006757 | 0.020000 | 0.007273 |
| `gem_proj_quality` | 7 | 0.189189 | 0.326667 | 0.200000 |
| `attn_gem_proj_quality` | 19 | 0.182432 | 0.293333 | 0.178182 |
| `part_attn_gem_proj_quality` | 7 | 0.229730 | 0.366667 | 0.141818 |

## Interpretation

The result rejects the first stronger-feature attempt as a deployable
proposal-quality gate. Projection and attention heads do learn a stronger
reject signal than ordinary mean/max pooling, but the retained valid proposal
rate drops too much and the kept precision still does not meet the guard.

This narrows the diagnosis:

- `exp_003` showed the track-confirmed label has oracle headroom.
- `exp_004` showed raw score/scalar/meanmax features are too weak.
- `exp_005` shows trainable spatial pooling improves negative rejection but
  still cannot satisfy the precision-retention tradeoff.
- The stress block `501-600` remains unsolved; precision stays around
  `0.35` for all variants.

## Failed Attempts / Caveats

- CPU smoke only checked wiring:
  `outputs/m3ot_reid/exp_20260524_005_smoke_spatial_pooling_quality_1_20_cpu/`.
- The trainable heads are still frozen-YOLO adapters; no YOLO detector loss was
  changed.
- Threshold selection often falls to the minimum grid value for trainable
  variants, indicating the model scores are poorly calibrated for the strict
  multi-block guard.

## Decision

Rejected as a deployable source1 proposal-quality gate. Keep as diagnostic:
trainable GeM/projection/attention pooling adds reject signal but is not enough
to safely preserve valid proposals and reject invalid proposals across blocks.

## Next Actions

- [ ] Do not connect this head to fusion.
- [ ] Do not modify YOLO loss based on this adapter result.
- [ ] Next experiment should test true detector-head auxiliary training or add
  explicit temporal supervision/features, because frozen ROI adapters are now
  negative twice.
