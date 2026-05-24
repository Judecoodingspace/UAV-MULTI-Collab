# exp_20260520_006_osnet_embedding_promotion_probe

## Purpose

Test whether a lightweight OSNet embedding can directly improve the
promote/reject signal that currently limits learned M3OT cross-UAV fusion.

This is a single experiment, not a route map. It changes only the ReID
embedding used to score existing candidate pairs.

## Hypothesis

The current bottleneck is the `gem_proj` embedding, not threshold selection,
budget top-k, or pseudo-temporal smoothing.

Falsifiable claim:

```text
OSNet_x0_25 reid_similarity AUC >= 0.71
and OSNet_x0_25 AUC - gem_proj AUC >= +0.06
and Jetson Orin NX p95 feature latency < 5 ms / ROI
```

## Mermaid

```text
Mermaid/2026-05-20_osnet_embedding_promotion_probe.mmd
```

## Setup

- Dataset: M3OT `1/rgb` base and `2/rgb` support, sequence `*-08`
- Candidate labels:
  `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- Baseline score: existing `gem_proj` `reid_similarity` column
- Candidate score: lightweight local OSNet-x0.25 crop embedding cosine
- Device target: Jetson Orin NX `cuda:0`
- Deployment latency guard: p95 `<5 ms / ROI`

## Code Impact

Added:

```text
src/detection/osnet_reid.py
scripts/evaluate_m3ot_osnet_promotion_probe.py
tests/test_osnet_reid_probe.py
Mermaid/2026-05-20_osnet_embedding_promotion_probe.mmd
summary_md/experiments/2026-5-20/exp_20260520_006_osnet_embedding_promotion_probe.md
```

Important implementation caveat:

```text
torchreid is not installed in this workspace.
```

The repo now contains a dependency-free lightweight OSNet-x0.25 style model
and supports loading a formal checkpoint through:

```text
--osnet-checkpoint <path>
```

If no checkpoint is provided, `run_metadata.json` records:

```json
"random_init": true
```

Random-init AUC is only a wiring diagnostic and cannot support the experiment
claim.

## Minimal Smoke Command

```bash
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --output-dir outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe_smoke_cpu \
  --frame-start 301 \
  --frame-end 302 \
  --device cpu \
  --batch-size 4 \
  --latency-smoke \
  --latency-batch-sizes 1 2 \
  --latency-runs 2 \
  --latency-warmup 1
```

## Formal Command

Run with a real OSNet checkpoint:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --osnet-checkpoint weights/osnet_x0_25_msmt17.pt \
  --output-dir outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe \
  --frame-start 301 \
  --frame-end 330 \
  --device cuda:0 \
  --batch-size 64 \
  --latency-smoke \
  --latency-batch-sizes 1 8 16 \
  --latency-runs 30 \
  --latency-warmup 5
```

If smoke passes, rerun with:

```text
--frame-start 1 --frame-end 600
```

## Output

```text
outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe/
```

Key files:

```text
osnet_candidate_scores.csv
osnet_vs_gem_proj_auc_by_block.csv
jetson_osnet_latency_smoke.csv
run_metadata.json
```

## Pass / Fail Criteria

Pass only if all conditions hold:

| Criterion | Threshold |
| --- | ---: |
| smoke AUC, frames `301-330` | `>= 0.71` |
| smoke delta over gem_proj | `>= +0.06` |
| Jetson p95 latency | `< 5 ms / ROI` |
| full AUC, frames `1-600` | `>= 0.70` |
| full block AUC, excluding sparse `501-600` caveat | `>= 0.65` |

Fail if any condition is missed, or if `random_init=true`.

## Meaning If Passed

The signal bottleneck is likely the current `gem_proj` embedding. OSNet becomes
the next embedding candidate to plug into the learned promotion calibrator and
then evaluate at detection level.

## Meaning If Failed

A simple ReID backbone swap is not enough. The next step should not be more
calibrator or pseudo-temporal tuning; it should move toward true tracker
association, geometry/kinematic constraints, or a different promotion-candidate
definition.

## Verification

```bash
python -m py_compile src/detection/osnet_reid.py scripts/evaluate_m3ot_osnet_promotion_probe.py
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_osnet_reid_probe.py
```

CPU random-init wiring smoke completed:

```text
outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe_smoke_cpu/
```

Smoke summary:

| Field | Value |
| --- | ---: |
| `random_init` | `true` |
| selected rows | 16 |
| selected positives | 4 |
| random-init OSNet AUC | 0.416667 |
| same-row gem_proj AUC | 0.916667 |

This smoke verifies output schema and latency path only. It is not evidence
against OSNet because no trained OSNet checkpoint was loaded.

## Current Status

Implementation is complete. No formal OSNet AUC claim has been made because no
OSNet checkpoint is present in the workspace.
