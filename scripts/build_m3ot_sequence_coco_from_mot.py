#!/usr/bin/env python3
"""Build a COCO-style annotation file for one M3OT MOT sequence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from PIL import Image


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert one M3OT MOT sequence gt.txt to COCO JSON.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category-id", type=int, default=1)
    parser.add_argument("--category-name", type=str, default="vehicle")
    return parser.parse_args()


def _load_gt(path: Path) -> Dict[int, List[tuple[float, float, float, float]]]:
    by_frame: Dict[int, List[tuple[float, float, float, float]]] = defaultdict(list)
    with path.expanduser().open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 fields")
            frame = int(float(parts[0]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            if w > 0 and h > 0:
                by_frame[frame].append((x, y, w, h))
    return dict(by_frame)


def main() -> None:
    args = _parse_args()
    image_dir = args.image_dir.expanduser().resolve()
    gt_by_frame = _load_gt(args.gt)
    image_paths = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    images = []
    annotations = []
    ann_id = 1
    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        frame = int(image_path.stem)
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": int(width),
                "height": int(height),
            }
        )
        for x, y, w, h in gt_by_frame.get(frame, []):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(args.category_id),
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": int(args.category_id), "name": str(args.category_name)}],
    }
    args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"images={len(images)}")
    print(f"annotations={len(annotations)}")
    print(f"saved={args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
