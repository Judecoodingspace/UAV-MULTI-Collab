# exp_20260524_003_track_aware_proposal_quality_oracle

## Purpose

Test whether MOT track IDs can provide a detector/proposal-level oracle label
that separates locally valid proposals from invalid proposals before changing
YOLO training or adding an auxiliary loss.

## Hypothesis

If a source1 proposal matches a GT track that persists inside a local temporal
window, it is a reliable local-valid proposal. If a high/low-confidence proposal
does not match any GT track, it is an invalid proposal that a later
proposal-quality head should learn to suppress.

## Setup

- Device: Jetson `cuda:0` for formal run; CPU only for 1-20 schema smoke.
- Weights: `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Weight class map: single M3OT vehicle class `0`
- Dataset: `data/M3OT/1/rgb/val/1-08/img1`
- GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Frames: `1-600`
- Proposal source: source1 detector proposals at `proposal_conf_thres=0.05`
- High-confidence subset: `score >= 0.25`
- Low-confidence promotion-like subset: `0.05 <= score < 0.25`, excluding IoU `>=0.50` overlap with B0
- Label grid: `match_iou in {0.30, 0.50}`, `neg_iou=0.10`, `persistence_window in {1,3,5}`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_track_aware_proposal_quality_oracle.py \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600
```

## Output

```text
outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/
```

Files:

- `proposal_track_labels.csv`
- `track_persistence_summary.csv`
- `oracle_filter_summary.csv`
- `oracle_filter_by_block.csv`
- `score_separability_summary.csv`
- `run_metadata.json`

## Key Metrics

Acceptance requires at least one label config to pass both `301-400` and
`401-500`: valid proposal retention `>=0.85`, invalid low-conf rejectable rate
`>=0.30`, and ambiguous rate `<=0.30`.

All scanned configs passed the acceptance rule. Representative strict row:

| Config | Block | Valid Retention | Invalid Low-Conf Rejectable | Ambiguous Rate | High-Conf Unconfirmed FP |
| --- | --- | ---: | ---: | ---: | ---: |
| IoU 0.50, window 3 | `301-400` | 0.986654 | 1.000000 | 0.059636 | 0.175151 |
| IoU 0.50, window 3 | `401-500` | 0.985411 | 1.000000 | 0.026786 | 0.191275 |
| IoU 0.50, window 3 | `501-600` | 0.970238 | 1.000000 | 0.010571 | 0.632653 |

Run size:

| Frames | Base Proposals | Label Rows | Device | Elapsed sec |
| ---: | ---: | ---: | --- | ---: |
| 600 | 6664 | 39984 | `cuda:0` | 36.885950 |

## Interpretation

The oracle label has useful headroom. Track-confirmed proposal labels preserve
nearly all valid proposals while cleanly marking low-confidence non-GT proposals
as rejectable across the required validation/test blocks.

The high-confidence unconfirmed FP diagnostic is important: it is moderate in
`301-500` but jumps above `0.63` in `501-600`. A later proposal-quality head
should use track-confirmed labels or temporal evidence, not raw detector score
alone.

## Failed Attempts / Caveats

- Default Codex sandbox hid Jetson GPU nodes (`/dev/nvmap`, `/dev/nvhost-*gpu`);
  `torch.cuda.is_available()` returned false there. Formal run used escalated
  execution on `cuda:0`.
- CPU smoke was run only for schema/debug:
  `outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle_smoke_1_20_cpu/`.
- This is an oracle/probe. It does not train or modify YOLO.
- The label uses GT track IDs and is not deployable directly.

## Decision

Accepted. This justifies the next experiment: train a proposal-quality head or
detector auxiliary target using track-confirmed proposal labels.

## Next Actions

- [ ] Design a training experiment for a proposal-quality head using these
  labels.
- [ ] Keep the first training step narrow: source1 proposals only, no source2,
  no ReID, no view relevance.
- [ ] Add held-out block checks so the high-conf FP behavior in `501-600` is not
  hidden by validation-only threshold selection.
