#!/usr/bin/env python3
"""
Convert DroneVehicle RGB/IR XML annotations into a YOLO-style dataset.

Expected validation layout after extracting the Hugging Face val.zip:

  val/
  ├── valimg/      RGB images
  ├── vallabel/    RGB XML labels
  ├── valimgr/     IR images
  └── vallabelr/   IR XML labels

The current project uses only the RGB path for formal RGB YOLO experiments:

  data/dronevehicle_yolo/
  ├── images/<split>/
  ├── labels/<split>/
  └── data.yaml

Notes:
- The original DroneVehicle directory is never modified.
- DroneVehicle mixes polygon and bndbox object annotations; both are converted
  to axis-aligned YOLO boxes.
- Vehicle categories are merged into a single class: 0 = vehicle.
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


VEHICLE_CLASS_ID = 0
VEHICLE_CLASS_NAME = "vehicle"
DRONEVEHICLE_VEHICLE_NAMES = {
    "car",
    "truck",
    "bus",
    "van",
    "feright car",
    "feright_car",
    "freight car",
    "freight_car",
}

MODALITY_DIRS = {
    "rgb": ("valimg", "vallabel"),
    "ir": ("valimgr", "vallabelr"),
}


@dataclass
class ConvertedObject:
    line: str
    clipped: bool = False


@dataclass
class ConversionStats:
    images: int = 0
    boxes: int = 0
    empty_labels: int = 0
    skipped_unknown_class: int = 0
    skipped_missing_box: int = 0
    skipped_invalid_box: int = 0
    clipped_boxes: int = 0


def class_names_for_scope(scope: str) -> set[str]:
    if scope == "all_vehicle":
        return set(DRONEVEHICLE_VEHICLE_NAMES)
    if scope == "car_only":
        return {"car"}
    raise ValueError(f"Unsupported class scope: {scope}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DroneVehicle XML annotations to YOLO format.")
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="DroneVehicle split root containing valimg/vallabel and optionally valimgr/vallabelr.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output dataset root, e.g. data/dronevehicle_yolo.",
    )
    parser.add_argument("--split", type=str, default="val", help="Target split name under images/<split> and labels/<split>.")
    parser.add_argument(
        "--modality",
        choices=tuple(MODALITY_DIRS),
        default="rgb",
        help="DroneVehicle modality to expose. Use rgb for the current RGB YOLO pipeline.",
    )
    parser.add_argument(
        "--class-scope",
        choices=("all_vehicle", "car_only"),
        default="all_vehicle",
        help="Which DroneVehicle categories to keep. Both scopes write a single YOLO class: 0=vehicle.",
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


def normalize_class_name(name: str | None) -> str:
    return (name or "").strip().lower()


def clip_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    *,
    width: int,
    height: int,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    original = (xmin, ymin, xmax, ymax)
    xmin = max(0.0, min(float(width), xmin))
    ymin = max(0.0, min(float(height), ymin))
    xmax = max(0.0, min(float(width), xmax))
    ymax = max(0.0, min(float(height), ymax))
    if xmax <= xmin or ymax <= ymin:
        return None, original != (xmin, ymin, xmax, ymax)
    return (xmin, ymin, xmax, ymax), original != (xmin, ymin, xmax, ymax)


def xyxy_to_yolo_line(
    box: tuple[float, float, float, float],
    *,
    width: int,
    height: int,
    class_id: int = VEHICLE_CLASS_ID,
) -> str:
    xmin, ymin, xmax, ymax = box
    box_width = xmax - xmin
    box_height = ymax - ymin
    cx = (xmin + box_width / 2.0) / float(width)
    cy = (ymin + box_height / 2.0) / float(height)
    nw = box_width / float(width)
    nh = box_height / float(height)
    return f"{class_id} {cx:.8f} {cy:.8f} {nw:.8f} {nh:.8f}"


def object_xyxy(obj: ET.Element) -> tuple[float, float, float, float] | None:
    polygon = obj.find("polygon")
    if polygon is not None:
        xs = [float(polygon.findtext(f"x{i}")) for i in range(1, 5)]
        ys = [float(polygon.findtext(f"y{i}")) for i in range(1, 5)]
        return min(xs), min(ys), max(xs), max(ys)

    bndbox = obj.find("bndbox")
    if bndbox is not None:
        return (
            float(bndbox.findtext("xmin")),
            float(bndbox.findtext("ymin")),
            float(bndbox.findtext("xmax")),
            float(bndbox.findtext("ymax")),
        )

    return None


def yolo_line_from_object(
    obj: ET.Element,
    *,
    width: int,
    height: int,
    allowed_class_names: set[str] | None = None,
) -> ConvertedObject | None:
    allowed = DRONEVEHICLE_VEHICLE_NAMES if allowed_class_names is None else allowed_class_names
    class_name = normalize_class_name(obj.findtext("name"))
    if class_name not in allowed:
        return None

    raw_box = object_xyxy(obj)
    if raw_box is None:
        return None

    clipped_box, clipped = clip_box(*raw_box, width=width, height=height)
    if clipped_box is None:
        return None
    return ConvertedObject(line=xyxy_to_yolo_line(clipped_box, width=width, height=height), clipped=clipped)


def write_data_yaml(output_root: Path) -> None:
    lines = [
        f"path: {output_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        f"  {VEHICLE_CLASS_ID}: {VEHICLE_CLASS_NAME}",
    ]
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_split(
    *,
    source_root: Path,
    output_root: Path,
    split: str,
    modality: str,
    class_scope: str,
    image_mode: str,
    overwrite: bool,
) -> ConversionStats:
    image_dir_name, label_dir_name = MODALITY_DIRS[modality]
    image_src_dir = source_root / image_dir_name
    label_src_dir = source_root / label_dir_name
    image_out_dir = output_root / "images" / split
    label_out_dir = output_root / "labels" / split

    if not image_src_dir.is_dir():
        raise FileNotFoundError(f"DroneVehicle image directory not found: {image_src_dir}")
    if not label_src_dir.is_dir():
        raise FileNotFoundError(f"DroneVehicle label directory not found: {label_src_dir}")

    image_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)
    write_data_yaml(output_root)

    image_paths = sorted(
        path for path in image_src_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found under {image_src_dir}")

    stats = ConversionStats()
    allowed_class_names = class_names_for_scope(class_scope)

    for image_path in image_paths:
        label_src = label_src_dir / f"{image_path.stem}.xml"
        if not label_src.is_file():
            raise FileNotFoundError(f"Missing annotation for image {image_path.name}: {label_src}")

        with Image.open(image_path) as image:
            width, height = image.size

        root = ET.parse(label_src).getroot()
        yolo_lines: list[str] = []
        for obj in root.findall("object"):
            class_name = normalize_class_name(obj.findtext("name"))
            if class_name not in allowed_class_names:
                stats.skipped_unknown_class += 1
                continue
            raw_box = object_xyxy(obj)
            if raw_box is None:
                stats.skipped_missing_box += 1
                continue
            clipped_box, clipped = clip_box(*raw_box, width=width, height=height)
            if clipped_box is None:
                stats.skipped_invalid_box += 1
                continue
            if clipped:
                stats.clipped_boxes += 1
            yolo_lines.append(xyxy_to_yolo_line(clipped_box, width=width, height=height))

        image_dst = image_out_dir / image_path.name
        label_dst = label_out_dir / f"{image_path.stem}.txt"
        link_or_copy_image(image_path, image_dst, image_mode=image_mode, overwrite=overwrite)
        label_dst.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        stats.images += 1
        stats.boxes += len(yolo_lines)
        if not yolo_lines:
            stats.empty_labels += 1

    return stats


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    split = args.split.strip() or "val"

    stats = convert_split(
        source_root=source_root,
        output_root=output_root,
        split=split,
        modality=args.modality,
        class_scope=args.class_scope,
        image_mode=args.image_mode,
        overwrite=args.overwrite,
    )

    print(f"source_root:           {source_root}")
    print(f"output_root:           {output_root}")
    print(f"split:                 {split}")
    print(f"modality:              {args.modality}")
    print(f"class_scope:           {args.class_scope}")
    print(f"image_mode:            {args.image_mode}")
    print(f"images:                {stats.images}")
    print(f"boxes:                 {stats.boxes}")
    print(f"empty_labels:          {stats.empty_labels}")
    print(f"skipped_unknown_class: {stats.skipped_unknown_class}")
    print(f"skipped_missing_box:   {stats.skipped_missing_box}")
    print(f"skipped_invalid_box:   {stats.skipped_invalid_box}")
    print(f"clipped_boxes:         {stats.clipped_boxes}")
    print(f"data_yaml:             {output_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
