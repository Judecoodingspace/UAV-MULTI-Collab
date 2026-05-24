#!/usr/bin/env python3
"""Convert existing M3OT sequence folders with MOT gt.txt to YOLO format.

Unlike the COCO JSON converter, this reads the gt.txt next to each extracted
sequence directory, avoiding stale absolute paths in JSON annotations.
Images are symlinked; labels are written as YOLO txt files.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


MotBox = Tuple[float, float, float, float, int]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert M3OT MOT sequence folders to YOLO vehicle format.")
    parser.add_argument("--m3ot-root", type=Path, default=Path("data/M3OT"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/m3ot_yolo_vehicle_mot"))
    parser.add_argument("--sources", nargs="+", default=["1", "2"], choices=["1", "2"])
    parser.add_argument("--modalities", nargs="+", default=["rgb", "ir"], choices=["rgb", "ir"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--image-ext", type=str, default="")
    parser.add_argument("--overwrite-labels", action="store_true")
    return parser.parse_args()


def _read_seqinfo(seq_dir: Path) -> Dict[str, str]:
    path = seq_dir / "seqinfo.ini"
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    parser = configparser.ConfigParser()
    parser.read(path)
    if parser.has_section("Sequence"):
        out.update(dict(parser.items("Sequence")))
    return out


def _load_gt(path: Path) -> Dict[int, List[MotBox]]:
    by_frame: Dict[int, List[MotBox]] = defaultdict(list)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 fields")
            frame = int(float(parts[0]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            by_frame[frame].append((x, y, w, h, class_id))
    return dict(by_frame)


def _yolo_line(box: MotBox, *, width: float, height: float, class_id: int) -> str | None:
    x, y, w, h, _ = box
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        return None
    x1 = max(0.0, min(float(x), width))
    y1 = max(0.0, min(float(y), height))
    x2 = max(0.0, min(float(x + w), width))
    y2 = max(0.0, min(float(y + h), height))
    if x2 <= x1 or y2 <= y1:
        return None
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return f"{class_id} {cx / width:.6f} {cy / height:.6f} {bw / width:.6f} {bh / height:.6f}"


def _ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        dst.unlink()
    dst.symlink_to(src.resolve())


def _sequence_dirs(root: Path, source: str, modality: str, split: str) -> List[Path]:
    split_dir = root / source / modality / split
    if not split_dir.is_dir():
        return []
    return [child for child in sorted(split_dir.iterdir()) if child.is_dir() and (child / "img1").is_dir()]


def _image_paths(seq_dir: Path, ext_override: str) -> List[Path]:
    img_dir = seq_dir / "img1"
    if ext_override:
        ext = ext_override if ext_override.startswith(".") else f".{ext_override}"
        return sorted(path for path in img_dir.iterdir() if path.is_file() and path.suffix.lower() == ext.lower())
    return sorted(path for path in img_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def _frame_id(path: Path) -> int:
    return int(path.stem)


def _rel_seq(source: str, modality: str, seq_name: str) -> str:
    return f"{source}_{modality}_{seq_name}".replace("/", "_")


def _convert_sequence(
    *,
    seq_dir: Path,
    output_dir: Path,
    source: str,
    modality: str,
    split: str,
    class_id: int,
    image_ext: str,
    overwrite_labels: bool,
    split_list,
) -> Dict[str, object]:
    seqinfo = _read_seqinfo(seq_dir)
    width = float(seqinfo.get("imwidth", 640))
    height = float(seqinfo.get("imheight", 512))
    gt = _load_gt(seq_dir / "gt" / "gt.txt")
    rel_seq = _rel_seq(source, modality, seq_dir.name)
    images = _image_paths(seq_dir, image_ext)
    image_count = 0
    box_count = 0
    empty_labels = 0
    invalid_boxes = 0
    for image_path in images:
        frame = _frame_id(image_path)
        dst_image = output_dir / "images" / split / rel_seq / image_path.name
        dst_label = output_dir / "labels" / split / rel_seq / f"{image_path.stem}.txt"
        _ensure_symlink(image_path, dst_image)
        if overwrite_labels or not dst_label.exists():
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            lines: List[str] = []
            for box in gt.get(frame, []):
                line = _yolo_line(box, width=width, height=height, class_id=class_id)
                if line is None:
                    invalid_boxes += 1
                    continue
                lines.append(line)
            dst_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            box_count += len(lines)
            if not lines:
                empty_labels += 1
        split_list.write(str(dst_image) + "\n")
        image_count += 1
    return {
        "source": source,
        "modality": modality,
        "split": split,
        "sequence": seq_dir.name,
        "images": image_count,
        "gt_frames": len(gt),
        "boxes": box_count,
        "empty_labels": empty_labels,
        "invalid_boxes": invalid_boxes,
        "width": int(width),
        "height": int(height),
    }


def _clear_split_lists(output_dir: Path, splits: Iterable[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        path = output_dir / f"{split}.txt"
        if path.exists():
            path.unlink()


def _write_yaml(output_dir: Path) -> None:
    (output_dir / "m3ot_vehicle.yaml").write_text(
        f"path: {output_dir.resolve()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "names:\n"
        "  0: vehicle\n",
        encoding="utf-8",
    )


def _write_summary(output_dir: Path, rows: Sequence[Dict[str, object]]) -> None:
    fields = [
        "source",
        "modality",
        "split",
        "sequence",
        "images",
        "gt_frames",
        "boxes",
        "empty_labels",
        "invalid_boxes",
        "width",
        "height",
    ]
    with (output_dir / "conversion_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    root = args.m3ot_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    _clear_split_lists(output_dir, args.splits)
    rows: List[Dict[str, object]] = []
    for split in args.splits:
        with (output_dir / f"{split}.txt").open("a", encoding="utf-8") as split_list:
            for source in args.sources:
                for modality in args.modalities:
                    for seq_dir in _sequence_dirs(root, source, modality, split):
                        rows.append(
                            _convert_sequence(
                                seq_dir=seq_dir,
                                output_dir=output_dir,
                                source=source,
                                modality=modality,
                                split=split,
                                class_id=args.class_id,
                                image_ext=args.image_ext,
                                overwrite_labels=args.overwrite_labels,
                                split_list=split_list,
                            )
                        )
    _write_yaml(output_dir)
    _write_summary(output_dir, rows)
    print("=" * 96)
    print(f"output_dir={output_dir}")
    print(f"sequences={len(rows)}")
    print(f"yaml={output_dir / 'm3ot_vehicle.yaml'}")
    print(f"summary={output_dir / 'conversion_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
