#!/usr/bin/env python3
"""Draw M3OT MOT-format GT boxes on selected frames for visual sanity checks."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2


BoxRow = Tuple[int, int, float, float, float, float, float, int, float]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize M3OT MOT GT boxes.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="*", default=[])
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--frame-step", type=int, default=50)
    parser.add_argument("--image-ext", type=str, default=".PNG")
    return parser.parse_args()


def _load_gt(path: Path) -> Dict[int, List[BoxRow]]:
    by_frame: Dict[int, List[BoxRow]] = defaultdict(list)
    with path.expanduser().open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 fields")
            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            by_frame[frame].append((frame, track_id, x, y, w, h, conf, class_id, visibility))
    return dict(by_frame)


def _select_frames(gt_by_frame: Dict[int, List[BoxRow]], explicit: Sequence[int], max_frames: int, frame_step: int) -> List[int]:
    if explicit:
        return sorted(dict.fromkeys(int(frame) for frame in explicit))
    frames = sorted(gt_by_frame)
    if not frames:
        return []
    selected: List[int] = []
    target = frames[0]
    frame_set = set(frames)
    while len(selected) < max_frames and target <= frames[-1]:
        candidates = [frame for frame in frames if frame >= target]
        if not candidates:
            break
        frame = candidates[0]
        if frame in frame_set:
            selected.append(frame)
        target = frame + max(1, frame_step)
    return selected[:max_frames]


def _frame_path(image_dir: Path, frame: int, ext: str) -> Path:
    suffix = ext if ext.startswith(".") else f".{ext}"
    return image_dir / f"{frame:06d}{suffix}"


def _draw_frame(image_path: Path, boxes: Sequence[BoxRow], output_path: Path) -> Dict[str, str]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return {
            "frame": image_path.stem,
            "image_path": str(image_path),
            "output_path": "",
            "image_found": "false",
            "n_gt": str(len(boxes)),
            "n_out_of_bounds": "",
            "min_x": "",
            "min_y": "",
            "max_x": "",
            "max_y": "",
        }
    height, width = image.shape[:2]
    out_of_bounds = 0
    min_x = width
    min_y = height
    max_x = 0.0
    max_y = 0.0
    for _, track_id, x, y, w, h, _, class_id, visibility in boxes:
        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + w))
        y2 = int(round(y + h))
        min_x = min(min_x, float(x1))
        min_y = min(min_y, float(y1))
        max_x = max(max_x, float(x2))
        max_y = max(max_y, float(y2))
        if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
            out_of_bounds += 1
            color = (0, 0, 255)
        else:
            color = (0, 255, 255)
        cv2.rectangle(
            image,
            (max(0, x1), max(0, y1)),
            (min(width - 1, x2), min(height - 1, y2)),
            color,
            1,
        )
        label = f"{track_id}:{class_id}:{visibility:.1f}"
        cv2.putText(
            image,
            label,
            (max(0, x1), max(10, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return {
        "frame": image_path.stem,
        "image_path": str(image_path),
        "output_path": str(output_path),
        "image_found": "true",
        "n_gt": str(len(boxes)),
        "n_out_of_bounds": str(out_of_bounds),
        "min_x": f"{min_x:.2f}" if boxes else "",
        "min_y": f"{min_y:.2f}" if boxes else "",
        "max_x": f"{max_x:.2f}" if boxes else "",
        "max_y": f"{max_y:.2f}" if boxes else "",
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    fieldnames = [
        "frame",
        "image_path",
        "output_path",
        "image_found",
        "n_gt",
        "n_out_of_bounds",
        "min_x",
        "min_y",
        "max_x",
        "max_y",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    gt_by_frame = _load_gt(args.gt)
    frames = _select_frames(gt_by_frame, args.frames, args.max_frames, args.frame_step)
    if not frames:
        raise RuntimeError("No frames selected.")
    output_dir = args.output_dir.expanduser().resolve()
    rows: List[Dict[str, str]] = []
    for frame in frames:
        image_path = _frame_path(args.image_dir.expanduser(), frame, args.image_ext)
        output_path = output_dir / "overlays" / image_path.name
        rows.append(_draw_frame(image_path, gt_by_frame.get(frame, []), output_path))
    _write_csv(output_dir / "visual_check_summary.csv", rows)
    print("=" * 96)
    print(f"frames={len(frames)}")
    print(f"saved: {output_dir / 'overlays'}")
    print(f"saved: {output_dir / 'visual_check_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
