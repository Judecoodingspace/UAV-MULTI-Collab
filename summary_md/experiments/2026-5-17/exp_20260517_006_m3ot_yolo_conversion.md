# exp_20260517_006_m3ot_yolo_conversion

## Purpose

Prepare M3OT RGB/IR vehicle data for YOLO fine-tuning by converting extracted
M3OT sequence folders into YOLO label format.

## Hypothesis

The current `weights/best.pt` is not reliable on M3OT IR because of detector
domain mismatch. A YOLO-format M3OT dataset is needed before detector
fine-tuning can begin.

## Setup

- Raw dataset link: `data/M3OT -> /home/nvidia/datasets/M3OT_raw/M3OT`
- Output dataset: `data/m3ot_yolo_vehicle_mot`
- Sources: `1`, `2`
- Modalities: `rgb`, `ir`
- Splits: `train`, `val`
- Class mapping: `vehicle -> 0`
- Images: symlinked, not copied
- Labels: generated from per-sequence MOT `gt/gt.txt`

## Code Change

Added:

```text
scripts/convert_m3ot_coco_to_yolo.py
scripts/convert_m3ot_mot_to_yolo.py
```

The COCO converter exposed an annotation/path mismatch for `1/ir`; the
MOT-based converter is the accepted output for training because it reads the
`gt.txt` files next to the extracted image folders.

## Commands

Initial COCO conversion, kept only as a diagnostic:

```bash
python scripts/convert_m3ot_coco_to_yolo.py \
  --m3ot-root data/M3OT \
  --output-dir data/m3ot_yolo_vehicle \
  --sources 1 2 \
  --modalities rgb ir \
  --splits train val \
  --category-id 1 \
  --class-id 0 \
  --overwrite-labels
```

Accepted MOT-derived conversion:

```bash
python scripts/convert_m3ot_mot_to_yolo.py \
  --m3ot-root data/M3OT \
  --output-dir data/m3ot_yolo_vehicle_mot \
  --sources 1 2 \
  --modalities rgb ir \
  --splits train val \
  --class-id 0 \
  --overwrite-labels
```

## Output

Accepted training dataset:

```text
data/m3ot_yolo_vehicle_mot/
```

Key files:

```text
m3ot_vehicle.yaml
train.txt
val.txt
conversion_summary.csv
images/train/...   # symlinks
images/val/...     # symlinks
labels/train/...
labels/val/...
```

Important path rule: `train.txt` and `val.txt` should contain the YOLO symlink
image paths under `data/m3ot_yolo_vehicle_mot/images/...`, not the resolved raw
M3OT paths. Ultralytics finds labels by replacing `/images/` with `/labels/`;
resolved raw paths therefore break label discovery.

YAML:

```yaml
path: /home/nvidia/uav-multi-collab/data/m3ot_yolo_vehicle_mot
train: train.txt
val: val.txt
names:
  0: vehicle
```

## Key Metrics

MOT-derived conversion:

| Split | Images |
| --- | ---: |
| train | 17261 |
| val | 2400 |
| total | 19661 |

Label validation:

| Metric | Value |
| --- | ---: |
| Label files | 19661 |
| Nonempty label files | 19611 |
| Boxes | 249826 |
| Bad labels | 0 |

Important sequence-level checks:

| Sequence | Split | Images | Boxes | Empty Labels |
| --- | --- | ---: | ---: | ---: |
| `1/ir/val/1-08T` | val | 600 | 5602 | 49 |
| `2/ir/val/2-08T` | val | 600 | 7872 | 0 |
| `1/rgb/val/1-08` | val | 600 | 5738 | 0 |
| `2/rgb/val/2-08` | val | 600 | 8043 | 0 |

## Interpretation

The accepted YOLO dataset should use the MOT-derived conversion, not the
COCO-derived conversion. The COCO JSON files contain stale absolute paths and,
for `1/ir`, a train/val sequence mismatch:

- COCO-derived `1/ir/train` missed `600` images.
- COCO-derived `1/ir/val` missed all `600` images.

The MOT-derived converter reads the extracted folder structure directly and
correctly includes `1/ir/val/1-08T`, which was already visually checked in
`exp_20260517_005`.

## Decision

Use `data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml` for M3OT detector
fine-tuning. Do not use `data/m3ot_yolo_vehicle` for training unless the COCO
path mismatch is explicitly fixed.

## Failed Attempts / Caveats

- The COCO-derived conversion output remains on disk as a diagnostic artifact,
  but it is not recommended for training.
- Images are symlinks into `data/M3OT`; deleting or moving the raw M3OT folder
  will break the YOLO dataset.
- This conversion does not train a detector yet.
- The fine-tune smoke later exposed and fixed the image-list path issue above.

## Next Actions

- [x] Run a small YOLO fine-tuning smoke with
      `data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml`.
- [ ] Prefer training on a workstation/server if longer fine-tuning is needed.
- [ ] Re-evaluate M3OT RGB and IR B0/B1 after fine-tuning before revisiting
      semantic fusion.
