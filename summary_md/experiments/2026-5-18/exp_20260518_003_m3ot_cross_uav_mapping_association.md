# exp_20260518_003_m3ot_cross_uav_mapping_association

## Purpose

Test whether M3OT true cross-UAV RGB fusion can be rescued by mapping
`2/rgb` proposal boxes into the `1/rgb` image plane before applying the existing
B2/B3 proposal clustering.

This experiment keeps the paper direction close to multi-UAV collaborative
perception: `proposal-rich` is treated as the communication representation,
while the key question is whether cross-UAV association can make proposals from
one UAV useful to another UAV.

## Hypothesis

The previous M3OT `1/rgb` + `2/rgb` failure was caused by coordinate mismatch,
not by the proposal-rich representation itself. If a learned cross-source
mapping aligns boxes well enough, mapped B2/B3 should improve recall without
the false-positive explosion seen with raw image-space association.

## Setup

- Device:
  - Mapping diagnosis: CPU
  - CLI smoke: CPU smoke only
- Fine-tuned weights:
  `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt`
- Class map: M3OT fine-tuned single class, `0=vehicle`
- Target/base source: `data/M3OT/1/rgb/val/1-08/img1`
- Support source: `data/M3OT/2/rgb/val/2-08/img1`
- Target GT: `data/M3OT/1/rgb/val/1-08/gt/gt.txt`
- Support GT: `data/M3OT/2/rgb/val/2-08/gt/gt.txt`
- Calibration split: frames `1-300`
- Test split: frames `301-600`
- Mapping candidates: `identity`, `affine`, `poly2`
- Mapping selection: best calibration pass rate, then calibration IoU p50,
  then lower calibration normalized center-distance p50
- Test-time fusion: detector/proposal only; no GT track ID used by fusion

## Code Change

Added:

```text
src/detection/box_mapping.py
scripts/fit_m3ot_cross_source_mapping.py
```

Updated:

```text
scripts/run_m3ot_real_source_smoke.py
```

The real-source smoke now supports:

```text
--frame-start / --frame-end
--source-mapping-json
--map-non-base-to-base
```

When mapping is enabled, it emits both the old raw image-space baseline and the
new mapped rows:

```text
B2_RECALL_IMAGE
B2_RECALL_MAPPED
B3_TUNED_IMAGE
B3_TUNED_MAPPED
```

## Commands

Syntax check:

```bash
python -m py_compile \
  src/detection/box_mapping.py \
  scripts/fit_m3ot_cross_source_mapping.py \
  scripts/run_m3ot_real_source_smoke.py
```

Mapping smoke:

```bash
python scripts/fit_m3ot_cross_source_mapping.py \
  --source-a-id m3ot_1_rgb \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_smoke_calib50_test50 \
  --calib-start-frame 1 \
  --calib-end-frame 50 \
  --test-start-frame 51 \
  --test-end-frame 100 \
  --mapping-kind identity affine poly2 \
  --image-width 640 \
  --image-height 512
```

Formal mapping diagnosis:

```bash
python scripts/fit_m3ot_cross_source_mapping.py \
  --source-a-id m3ot_1_rgb \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_calib300_test300 \
  --calib-start-frame 1 \
  --calib-end-frame 300 \
  --test-start-frame 301 \
  --test-end-frame 600 \
  --mapping-kind identity affine poly2 \
  --image-width 640 \
  --image-height 512
```

Mapped fusion CLI smoke:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/run_m3ot_real_source_smoke.py \
  --source m3ot_1_rgb=data/M3OT/1/rgb/val/1-08/img1 \
  --source m3ot_2_rgb=data/M3OT/2/rgb/val/2-08/img1 \
  --base-source-id m3ot_1_rgb \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/backend_review_smoke/exp_20260518_003_m3ot_1_2_rgb_mapped_cli_smoke_cpu_n1 \
  --device cpu \
  --gt-coco data/M3OT/Annotations/1/rgb/val_cocoformat.json \
  --gt-category-id 1 \
  --pred-class-id 0 \
  --target-class-ids 0 \
  --frame-start 301 \
  --frame-end 301 \
  --max-images 1 \
  --runs 1 \
  --source-mapping-json outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_calib300_test300/mapping.json \
  --map-non-base-to-base
```

## Output

```text
outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_smoke_calib50_test50/
outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_calib300_test300/
outputs/backend_review_smoke/exp_20260518_003_m3ot_1_2_rgb_mapped_cli_smoke_cpu_n1/
```

Key files:

```text
mapping.json
mapping_summary.csv
mapping_pair_detail.csv
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
```

## Key Metrics

### Mapping Smoke, Frames 1-50 -> 51-100

| Split | Mapping | Pairs | Pass Rate | IoU p50 | Norm Center Dist p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| calibration | identity | 253 | 0.000000 | 0.000000 | 10.445468 |
| test | identity | 222 | 0.000000 | 0.000000 | 11.299391 |
| calibration | affine | 253 | 0.383399 | 0.226894 | 0.377916 |
| test | affine | 205 | 0.000000 | 0.000000 | 1.163974 |
| calibration | poly2 | 253 | 0.600791 | 0.353224 | 0.269019 |
| test | poly2 | 222 | 0.022523 | 0.000000 | 1.156408 |

The smoke shows strong overfitting: `poly2` can align a short calibration
window but does not generalize to the next 50 frames.

### Formal Mapping, Frames 1-300 -> 301-600

| Split | Mapping | Pairs | Pass Rate | IoU p50 | Norm Center Dist p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| calibration | identity | 3254 | 0.000000 | 0.000000 | 11.697127 |
| test | identity | 1276 | 0.000000 | 0.000000 | 10.932300 |
| calibration | affine | 3254 | 0.000000 | 0.000000 | 10.303815 |
| test | affine | 1276 | 0.000000 | 0.000000 | 11.076799 |
| calibration | poly2 | 3245 | 0.001233 | 0.000000 | 8.898471 |
| test | poly2 | 1276 | 0.000000 | 0.000000 | 9.937973 |

The formal mapping does not meet the success criterion. A single global
`source2 -> source1` image-plane mapping is not sufficient for M3OT `1/rgb`
and `2/rgb` over the full sequence.

### Mapped Fusion CLI Smoke

The n1 CPU smoke validates that mapped and image-space rows are emitted:

```text
B0
B1
B2_RECALL_IMAGE
B2_RECALL_MAPPED
B3_TUNED_IMAGE
B3_TUNED_MAPPED
```

This smoke is a command-wiring check only. It is not a formal detection result.

## Interpretation

The implementation is ready for mapped association experiments, but the first
global mapping hypothesis is rejected.

The key finding is not just that old image-space B2/B3 fails; even a global
affine/poly2 calibration from GT tracks fails to generalize across the M3OT
cross-UAV sequence. This suggests the two UAV views are governed by time-varying
camera geometry, scene depth, or parallax that cannot be represented by one
image-plane mapping over hundreds of frames.

This result strengthens the paper direction:

- `proposal-rich` alone is not enough to claim multi-UAV collaboration.
- Cross-UAV collaboration needs an explicit association layer.
- A naive global learned image-plane mapping is still too weak.

## Decision

Do not run a formal mapped B2/B3 fusion matrix with this global mapping. It
would not support a valid multi-UAV collaboration claim.

Accept the new code as an experiment harness for future association baselines.
The next method should be one of:

- rolling/windowed mapping fitted on recent calibration frames
- track-aware association using temporal consistency
- appearance-assisted association using detector/ROI embeddings
- dataset-supported camera geometry if available

## Caveats

- The mapping uses GT track IDs only in calibration/diagnosis; online fusion
  does not use GT.
- The fusion smoke used CPU and one frame only because the mapping diagnosis
  already failed the formal success criterion.
- The CLI smoke used the original `1/rgb` COCO GT, which is acceptable for
  command wiring but should be replaced by MOT-derived GT for formal runs.

## Next Actions

- [ ] Implement a rolling/windowed mapping diagnostic, e.g. fit on frames
      `t-50..t-1` and test on frame `t`.
- [ ] If rolling mapping improves GT association, run mapped B2/B3 on the same
      windows with the fine-tuned M3OT detector.
- [ ] If rolling mapping remains weak, move to appearance-aware or track-aware
      association rather than more global polynomial fitting.
