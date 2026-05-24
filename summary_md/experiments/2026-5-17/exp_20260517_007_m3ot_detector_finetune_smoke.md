# exp_20260517_007_m3ot_detector_finetune_smoke

## Purpose

Verify that the M3OT MOT-derived YOLO dataset can be used to fine-tune a YOLO
detector on the Jetson, and that training produces reusable checkpoint files.

This is a wiring smoke, not a final detector-quality experiment.

## Hypothesis

If the dataset conversion is correct and the Jetson Python environment has the
needed training dependencies, a tiny balanced RGB/IR subset should train for one
epoch on `cuda:0`, validate, and save `best.pt` / `last.pt`.

## Setup

- Device: Jetson Orin, `cuda:0`
- Torch / CUDA: `torch-2.5.0a0+872d972e41.nv24.08`, CUDA visible outside the
  restricted sandbox
- Ultralytics: `8.3.154`
- Start weights: `weights/best.pt`
- Dataset base: `data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml`
- Smoke dataset: balanced subset under
  `outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/subset/`
- Train images: `256`
- Val images: `128`
- Class mapping: `vehicle -> 0`
- Epochs: `1`
- Batch: `4`
- Image size: `640`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp MPLCONFIGDIR=/tmp yolo detect train \
  model=weights/best.pt \
  data=outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/subset/m3ot_vehicle_smoke.yaml \
  imgsz=640 epochs=1 batch=4 device=0 workers=0 \
  project=outputs/train_m3ot \
  name=exp_20260517_007_m3ot_detector_finetune_smoke \
  exist_ok=True plots=False val=True save=True verbose=True
```

## Output

```text
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/
```

Saved checkpoints:

```text
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/weights/best.pt
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/weights/last.pt
```

## Key Metrics

Validation on the 128-image smoke val subset:

| Epoch | Train Box Loss | Train Cls Loss | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.9009 | 2.3910 | 0.64958 | 0.73750 | 0.68183 | 0.34960 |

Final Ultralytics validation log reported:

```text
all 128 images, 1360 instances, P=0.649, R=0.738, mAP50=0.682, mAP50-95=0.349
Speed: 0.7ms preprocess, 10.8ms inference, 6.4ms postprocess per image
```

## Interpretation

The detector fine-tuning chain is working:

- the MOT-derived YOLO labels resolve correctly from the subset image lists
- CUDA training runs on the Jetson
- validation runs after training
- `best.pt` and `last.pt` are saved

The result should not be treated as a trained M3OT detector. The subset is tiny
and the run used only one epoch, so the metrics mainly prove that the data path,
class map, training dependencies, and checkpoint output are correct.

## Failed Attempts / Caveats

- The first training attempt exposed missing Python dependencies:
  `cycler`, `kiwisolver`, and `psutil`. Installing them fixed import failures.
- The first subset generation also exposed that `train.txt` / `val.txt` must
  point to the YOLO symlink paths, not resolved raw M3OT paths. The MOT
  converter was corrected and the dataset was regenerated before this smoke.
- The `yolo` process returned exit code `1` after successful training and
  validation because Ultralytics tried to build a VSCode extension path from
  `YOLO_CONFIG_DIR=/tmp` and hit:

```text
IndexError: 1
```

This happened after checkpoint saving and final validation, so the experiment
output is usable. For future runs, prefer a deeper config directory such as
`YOLO_CONFIG_DIR=/tmp/ultralytics/config` to avoid this end-of-command logger
bug.

## Decision

Accepted as a successful fine-tuning smoke. Use this result to justify a longer
M3OT detector fine-tuning run, then re-evaluate RGB and IR detection before
returning to semantic fusion.

## Next Actions

- [ ] Run a longer M3OT fine-tune with train/val sources kept balanced.
- [ ] Evaluate the fine-tuned checkpoint separately on `1/rgb`, `2/rgb`,
      `1/ir`, and `2/ir`.
- [ ] Only revisit RGB/IR semantic fusion after IR B0/B1 quality is acceptable.
