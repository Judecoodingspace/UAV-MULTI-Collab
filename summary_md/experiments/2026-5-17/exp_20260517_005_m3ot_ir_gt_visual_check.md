# exp_20260517_005_m3ot_ir_gt_visual_check

## Purpose

Check whether the `1/ir` zero-TP result in `exp_20260517_004` is caused by a
bad image/GT pairing or by detector domain mismatch.

## Hypothesis

If `1/ir` images and GT are paired correctly, GT boxes should visibly land on
vehicles in the IR frames. Then the zero-TP detection result should be
interpreted as a model/domain issue, not a dataset path or annotation mismatch.

## Setup

- Source: `data/M3OT/1/ir/val/1-08T/img1`
- GT: `data/M3OT/1/ir/val/1-08T/gt/gt.txt`
- Output: `outputs/m3ot_visual_check/exp_20260517_005_1_ir_gt_visual_check/`
- Frames checked: `1, 50, 100, ..., 600`

## Code Change

Added:

```text
scripts/visualize_m3ot_mot_gt.py
```

The script reads MOT-format GT and writes overlay images plus a compact CSV
summary.

## Command

```bash
python scripts/visualize_m3ot_mot_gt.py \
  --image-dir data/M3OT/1/ir/val/1-08T/img1 \
  --gt data/M3OT/1/ir/val/1-08T/gt/gt.txt \
  --output-dir outputs/m3ot_visual_check/exp_20260517_005_1_ir_gt_visual_check \
  --frames 1 50 100 150 200 250 300 350 400 450 500 550 600 \
  --image-ext .PNG
```

OpenCV printed Jetson multimedia library warnings in the restricted sandbox,
but the images and CSV were written successfully.

## Output

```text
outputs/m3ot_visual_check/exp_20260517_005_1_ir_gt_visual_check/
```

Files:

```text
overlays/*.PNG
visual_check_summary.csv
```

## Key Observations

- All selected images were found.
- Selected frames contain reasonable GT counts, e.g. frame `200` has `22` GT
  boxes and frame `300` has `16`.
- `n_out_of_bounds=0` for all selected frames with GT.
- Manual visual inspection of frames `200`, `300`, and `500` shows yellow GT
  boxes placed on visible vehicles.

## Interpretation

The `1/ir` image/GT pairing is not obviously wrong. The zero-TP result from
`weights/best.pt` on `1/ir` is therefore best interpreted as detector domain
mismatch or class/score calibration failure on IR, not a broken dataset path.

## Decision

Do not spend effort tuning B2/B3 around the current `best.pt` IR proposals.
The next useful step is to create M3OT YOLO-format training data and fine-tune
or train a detector that supports IR and/or RGB+IR.

## Next Actions

- [ ] Convert M3OT RGB/IR annotations into YOLO format for detector training.
- [ ] Run a small YOLO fine-tuning smoke on M3OT vehicle.
- [ ] Re-evaluate IR-only B0/B1 after fine-tuning before revisiting RGB/IR
      fusion.
