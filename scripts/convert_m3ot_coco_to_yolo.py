#!/usr/bin/env python3
"""Convert M3OT COCO-format vehicle annotations to a YOLO dataset.

The converter creates labels and symlinks images instead of copying image bytes.
It maps M3OT category id 1 (vehicle) to YOLO class id 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert M3OT COCO annotations to YOLO vehicle format.")
    parser.add_argument("--m3ot-root", type=Path, default=Path("data/M3OT"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/m3ot_yolo_vehicle"))
    parser.add_argument("--sources", nargs="+", default=["1", "2"], choices=["1", "2"])
    parser.add_argument("--modalities", nargs="+", default=["rgb", "ir"], choices=["rgb", "ir"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--category-id", type=int, default=1)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--overwrite-labels", action="store_true")
    return parser.parse_args()


def _annotation_path(root: Path, source: str, modality: str, split: str) -> Path:
    return root / "Annotations" / source / modality / f"{split}_cocoformat.json"


def _sequence_from_coco_filename(file_name: str) -> str:
    path = Path(str(file_name))
    # Expected old path shape: .../<seq>/img1/000001.PNG
    try:
        return path.parents[1].name
    except IndexError as exc:
        raise ValueError(f"Cannot extract sequence from COCO file_name={file_name!r}") from exc


def _actual_image_path(root: Path, source: str, modality: str, split: str, file_name: str) -> Path:
    old = Path(str(file_name))
    seq = _sequence_from_coco_filename(file_name)
    return root / source / modality / split / seq / "img1" / old.name


def _safe_rel_name(source: str, modality: str, sequence: str) -> str:
    return f"{source}_{modality}_{sequence}".replace("/", "_")


def _xywh_to_yolo(box: Sequence[float], *, width: float, height: float) -> Tuple[float, float, float, float] | None:
    x, y, w, h = [float(value) for value in box]
    if width <= 0.0 or height <= 0.0 or w <= 0.0 or h <= 0.0:
        return None
    x1 = max(0.0, min(x, width))
    y1 = max(0.0, min(y, height))
    x2 = max(0.0, min(x + w, width))
    y2 = max(0.0, min(y + h, height))
    if x2 <= x1 or y2 <= y1:
        return None
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / width, cy / height, bw / width, bh / height


def _ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        dst.unlink()
    dst.symlink_to(src.resolve())


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"annotation json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _convert_one(
    *,
    root: Path,
    output_dir: Path,
    source: str,
    modality: str,
    split: str,
    category_id: int,
    class_id: int,
    overwrite_labels: bool,
) -> Dict[str, Any]:
    ann_path = _annotation_path(root, source, modality, split)
    data = _load_json(ann_path)
    annotations_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        if int(ann.get("category_id", -1)) != int(category_id):
            continue
        annotations_by_image[int(ann["image_id"])].append(ann)

    image_count = 0
    missing_images = 0
    box_count = 0
    empty_label_count = 0
    clipped_or_invalid = 0
    sequences = set()
    split_list_path = output_dir / f"{split}.txt"
    split_list_path.parent.mkdir(parents=True, exist_ok=True)

    with split_list_path.open("a", encoding="utf-8") as split_list:
        for image in data.get("images", []):
            image_id = int(image["id"])
            width = float(image.get("width", 0))
            height = float(image.get("height", 0))
            sequence = _sequence_from_coco_filename(str(image["file_name"]))
            sequences.add(sequence)
            rel_seq = _safe_rel_name(source, modality, sequence)
            src_image = _actual_image_path(root, source, modality, split, str(image["file_name"]))
            if not src_image.is_file():
                missing_images += 1
                continue
            dst_image = output_dir / "images" / split / rel_seq / src_image.name
            dst_label = output_dir / "labels" / split / rel_seq / f"{src_image.stem}.txt"
            _ensure_symlink(src_image, dst_image)

            if overwrite_labels or not dst_label.exists():
                dst_label.parent.mkdir(parents=True, exist_ok=True)
                lines: List[str] = []
                for ann in annotations_by_image.get(image_id, []):
                    yolo_box = _xywh_to_yolo(ann.get("bbox", []), width=width, height=height)
                    if yolo_box is None:
                        clipped_or_invalid += 1
                        continue
                    lines.append(
                        f"{class_id} "
                        + " ".join(f"{value:.6f}" for value in yolo_box)
                    )
                dst_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                if not lines:
                    empty_label_count += 1
                box_count += len(lines)
            split_list.write(str(dst_image.resolve()) + "\n")
            image_count += 1

    return {
        "source": source,
        "modality": modality,
        "split": split,
        "annotation_json": str(ann_path),
        "sequences": ",".join(sorted(sequences)),
        "images": image_count,
        "missing_images": missing_images,
        "boxes": box_count,
        "empty_labels": empty_label_count,
        "invalid_boxes": clipped_or_invalid,
    }


def _write_yaml(output_dir: Path, class_name: str = "vehicle") -> None:
    yaml_text = (
        f"path: {output_dir.resolve()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    (output_dir / "m3ot_vehicle.yaml").write_text(yaml_text, encoding="utf-8")


def _write_summary(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fields = [
        "source",
        "modality",
        "split",
        "annotation_json",
        "sequences",
        "images",
        "missing_images",
        "boxes",
        "empty_labels",
        "invalid_boxes",
    ]
    with (output_dir / "conversion_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _clear_split_lists(output_dir: Path, splits: Iterable[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        path = output_dir / f"{split}.txt"
        if path.exists():
            path.unlink()


def main() -> None:
    args = _parse_args()
    root = args.m3ot_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    _clear_split_lists(output_dir, args.splits)
    rows: List[Dict[str, Any]] = []
    for split in args.splits:
        for source in args.sources:
            for modality in args.modalities:
                rows.append(
                    _convert_one(
                        root=root,
                        output_dir=output_dir,
                        source=source,
                        modality=modality,
                        split=split,
                        category_id=args.category_id,
                        class_id=args.class_id,
                        overwrite_labels=args.overwrite_labels,
                    )
                )
    _write_yaml(output_dir)
    _write_summary(output_dir, rows)
    print("=" * 96)
    print(f"output_dir={output_dir}")
    print(f"rows={len(rows)}")
    print(f"yaml={output_dir / 'm3ot_vehicle.yaml'}")
    print(f"summary={output_dir / 'conversion_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
