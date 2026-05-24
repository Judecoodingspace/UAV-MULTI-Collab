#!/usr/bin/env python3
"""
Convert official VisDrone DET image/annotation folders into a YOLO-style dataset.

The source directory is expected to look like:

  VisDrone2019-DET-val/
  ├── images/
  └── annotations/

The output directory will look like:

  visdrone_det_yolo/
  ├── images/<split>/
  ├── labels/<split>/
  └── data.yaml

Notes:
- The original VisDrone directory is never modified.
- The derived YOLO labels only keep class + box information.
- Ignored regions / score=0 rows are skipped because YOLO labels have no native
  representation for them.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image


VISDRONE_CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert official VisDrone DET annotations to YOLO format.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Official VisDrone DET split directory containing images/ and annotations/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output dataset root, e.g. data/visdrone_det_yolo.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        help="Target split name under images/<split> and labels/<split>. If omitted, infer from source dir name.",
    )
    parser.add_argument(
        "--image-mode",
        choices=("copy", "symlink"),
        default="symlink",
        help="How to expose images in the derived dataset. Default: symlink.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing image/label files in the output split.",
    )
    return parser.parse_args()


def infer_split_name(source_dir: Path) -> str:
    name = source_dir.name.lower()
    if "train" in name:
        return "train"
    if "val" in name:
        return "val"
    if "test" in name:
        return "test"
    return "val"


def ensure_clean_target(path: Path, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"Target already exists: {path}. Use --overwrite to replace it.")
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def link_or_copy_image(src: Path, dst: Path, image_mode: str, overwrite: bool) -> None:
    ensure_clean_target(dst, overwrite=overwrite)
    if image_mode == "copy":
        shutil.copy2(src, dst)
        return
    dst.symlink_to(src.resolve())


def yolo_line_from_visdrone_row(
    fields: list[str],
    *,
    width: int,
    height: int,
) -> str | None:
    if len(fields) < 8:
        raise RuntimeError(f"Malformed VisDrone annotation row: {fields!r}")

    x = float(fields[0])
    y = float(fields[1])
    w = float(fields[2])
    h = float(fields[3])
    score = int(float(fields[4]))
    category = int(float(fields[5]))

    # Official VisDrone DET annotations use score=0 for ignored rows.
    if score <= 0:
        return None
    if not (1 <= category <= len(VISDRONE_CLASS_NAMES)):
        return None

    x = max(0.0, min(x, float(width)))
    y = max(0.0, min(y, float(height)))
    w = max(0.0, min(w, float(width) - x))
    h = max(0.0, min(h, float(height) - y))
    if w <= 0.0 or h <= 0.0:
        return None

    cx = (x + w / 2.0) / float(width)
    cy = (y + h / 2.0) / float(height)
    nw = w / float(width)
    nh = h / float(height)

    cls = category - 1
    return f"{cls} {cx:.8f} {cy:.8f} {nw:.8f} {nh:.8f}"


def write_data_yaml(output_root: Path) -> None:
    lines: list[str] = [
        f"path: {output_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for idx, name in enumerate(VISDRONE_CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    source_dir = args.source_dir.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    split = args.split.strip() or infer_split_name(source_dir)

    image_src_dir = source_dir / "images"
    ann_src_dir = source_dir / "annotations"
    image_out_dir = output_root / "images" / split
    label_out_dir = output_root / "labels" / split

    if not image_src_dir.is_dir():
        raise FileNotFoundError(f"VisDrone image directory not found: {image_src_dir}")
    if not ann_src_dir.is_dir():
        raise FileNotFoundError(f"VisDrone annotation directory not found: {ann_src_dir}")

    image_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)
    write_data_yaml(output_root)

    image_paths = sorted(
        [path for path in image_src_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not image_paths:
        raise RuntimeError(f"No images found under {image_src_dir}")

    converted_images = 0
    converted_boxes = 0
    ignored_rows = 0
    empty_labels = 0

    for image_path in image_paths:
        label_src = ann_src_dir / f"{image_path.stem}.txt"
        if not label_src.is_file():
            raise FileNotFoundError(f"Missing annotation for image {image_path.name}: {label_src}")

        with Image.open(image_path) as image:
            width, height = image.size

        yolo_lines: list[str] = []
        raw_text = label_src.read_text(encoding="utf-8").strip()
        if raw_text:
            for raw_line in raw_text.splitlines():
                fields = [item.strip() for item in raw_line.split(",")]
                converted = yolo_line_from_visdrone_row(fields, width=width, height=height)
                if converted is None:
                    ignored_rows += 1
                    continue
                yolo_lines.append(converted)

        image_dst = image_out_dir / image_path.name
        label_dst = label_out_dir / f"{image_path.stem}.txt"
        link_or_copy_image(image_path, image_dst, image_mode=args.image_mode, overwrite=args.overwrite)
        label_dst.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        converted_images += 1
        converted_boxes += len(yolo_lines)
        if not yolo_lines:
            empty_labels += 1

    print(f"source_dir:      {source_dir}")
    print(f"output_root:     {output_root}")
    print(f"split:           {split}")
    print(f"image_mode:      {args.image_mode}")
    print(f"images:          {converted_images}")
    print(f"boxes:           {converted_boxes}")
    print(f"ignored_rows:    {ignored_rows}")
    print(f"empty_labels:    {empty_labels}")
    print(f"data_yaml:       {output_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
