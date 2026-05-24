# exp_20260520_007_osnet_checkpoint_formal_probe

## Purpose

Run the formal next-step OSNet embedding smoke using an isolated `torchreid`
dependency install, without changing the global Python environment or existing
stable experiment scripts.

## Hypothesis

If the current promote/reject bottleneck is mainly the `gem_proj` embedding,
then a trained lightweight OSNet-x0.25 embedding should improve candidate-level
similarity AUC enough to clear:

```text
OSNet AUC >= 0.71
OSNet AUC - gem_proj AUC >= +0.06
Jetson p95 latency < 5 ms / ROI
```

## Mermaid

```text
Mermaid/2026-05-20_osnet_checkpoint_formal_probe.mmd
```

## Dependency Handling

Missing dependencies were installed into an isolated temporary directory:

```text
/tmp/uav_osnet_deps/
```

Installed there:

```text
torchreid
gdown
```

No global Python package install was performed. The probe uses the dependency
only when called with:

```text
--backend torchreid --torchreid-path /tmp/uav_osnet_deps
```

`torchreid` downloaded its OSNet-x0.25 ImageNet checkpoint to:

```text
/home/nvidia/.cache/torch/checkpoints/osnet_x0_25_imagenet.pth
```

This is ImageNet-pretrained OSNet, not a M3OT-trained ReID checkpoint.

## Code Change

Updated:

```text
src/detection/osnet_reid.py
scripts/evaluate_m3ot_osnet_promotion_probe.py
```

Added optional `torchreid` backend while keeping the previous local backend.

## Command

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --output-dir outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda \
  --frame-start 301 \
  --frame-end 330 \
  --device cuda:0 \
  --backend torchreid \
  --torchreid-path /tmp/uav_osnet_deps \
  --batch-size 64 \
  --latency-smoke \
  --latency-batch-sizes 1 8 16 \
  --latency-runs 30 \
  --latency-warmup 5
```

## Output

```text
outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda/
```

Key files:

```text
osnet_candidate_scores.csv
osnet_vs_gem_proj_auc_by_block.csv
jetson_osnet_latency_smoke.csv
run_metadata.json
```

## Results

Candidate-level smoke:

| Split | Samples | Positive | OSNet AUC | gem_proj AUC | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `301-330` | 178 | 62 | 0.609566 | 0.562013 | +0.047553 |

Jetson latency:

| Batch | Mean ms / ROI | P50 | P95 | Max |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 34.985986 | 34.988322 | 35.238821 | 35.395097 |
| 8 | 4.445840 | 4.431362 | 4.543550 | 4.595450 |
| 16 | 2.207750 | 2.192781 | 2.276996 | 2.313812 |

Success flags from `run_metadata.json`:

```json
{
  "random_init": false,
  "selected_osnet_auc": "0.609566",
  "selected_gem_proj_auc": "0.562013",
  "selected_delta_auc": "0.047553",
  "auc_pass": false,
  "block_pass": false,
  "latency_pass": false,
  "experiment_pass": false
}
```

## Interpretation

The experiment fails at the first smoke stage.

OSNet-x0.25 ImageNet-pretrained features improve over same-row `gem_proj` on
frames `301-330`, but the gain is too small:

```text
AUC 0.609566 < 0.71
delta +0.047553 < +0.06
```

Latency also fails the strict deployment criterion when batch size is `1`:

```text
batch1 p95 = 35.238821 ms / ROI
```

Batch `8` and `16` are below `5 ms / ROI`, but the planned criterion required
all reported deployment modes to satisfy the guard.

Because the smoke fails, the full `1-600` AUC run was not launched.

## Decision

Reject ImageNet-pretrained torchreid OSNet-x0.25 as a drop-in replacement for
the current `gem_proj` promotion embedding.

This does not reject a properly M3OT/person-ReID-trained OSNet checkpoint, but
it does reject the available off-the-shelf ImageNet checkpoint under the
current one-week probe.

## Meaning If Failed

The bottleneck is not solved by simply swapping in available OSNet-x0.25
ImageNet features. The next useful step should not be more threshold,
calibration, budget, or pseudo-temporal tuning. It should use a stronger
supervised ReID checkpoint, true tracker association, geometry/kinematic
constraints, or a different promotion-candidate definition.

## Failed Attempts / Caveats

- A CPU torchreid smoke was started first but was too slow and was terminated.
- `torchreid` import emits TensorBoard/protobuf warnings from unrelated global
  packages; the actual probe completed and wrote all outputs.
- `torchreid` provides ImageNet-pretrained OSNet-x0.25 by default. No
  domain-trained OSNet checkpoint was present in this workspace.

## Verification

```bash
python -m py_compile src/detection/osnet_reid.py scripts/evaluate_m3ot_osnet_promotion_probe.py
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_osnet_reid_probe.py
```

Result:

```text
3 passed
```
