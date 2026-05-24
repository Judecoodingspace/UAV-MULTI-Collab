#!/usr/bin/env python3
"""Diagnose M3OT IR predictions against MOT-format GT.

This script runs a YOLO checkpoint on selected frames, evaluates detections at
multiple confidence thresholds, and writes overlays plus distribution summaries.
It is meant for source-specific failure diagnosis, not for formal benchmarking.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.scale_aware_metrics import LabeledBox, ScoredBox, compute_count_metrics, iou_xyxy  # noqa: E402

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"ultralytics is required: {exc}") from exc


MotBox = Tuple[int, int, float, float, float, float, float, int, float]
PredBox = Tuple[float, float, float, float, float, int]
COMMON_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose M3OT IR predictions.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames.")
    parser.add_argument("--frames", type=int, nargs="*", default=[])
    parser.add_argument("--overlay-frames", type=int, nargs="*", default=[])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.10, 0.25])
    parser.add_argument("--predict-conf", type=float, default=0.001)
    parser.add_argument("--iou-thres", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=1000)
    return parser.parse_args()


def _load_gt(path: Path) -> Dict[int, List[MotBox]]:
    by_frame: Dict[int, List[MotBox]] = defaultdict(list)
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


def _list_images(image_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for path in sorted(image_dir.expanduser().iterdir()):
        if path.is_file() and path.suffix.lower() in COMMON_EXTS:
            out[int(path.stem)] = path
    return out


def _select_frames(images: Dict[int, Path], explicit: Sequence[int], max_frames: int) -> List[int]:
    frames = sorted(images)
    if explicit:
        selected = [int(frame) for frame in explicit if int(frame) in images]
    else:
        selected = frames
    if max_frames > 0:
        selected = selected[:max_frames]
    return selected


def _gt_labeled(gt_rows: Sequence[MotBox]) -> Tuple[LabeledBox, ...]:
    return tuple(
        LabeledBox(box=(x, y, x + w, y + h), class_id=1)
        for _, _, x, y, w, h, _, _, _ in gt_rows
        if w > 0 and h > 0
    )


def _pred_scored(pred_rows: Sequence[PredBox], threshold: float) -> Tuple[ScoredBox, ...]:
    return tuple(
        ScoredBox(score=score, box=(x1, y1, x2, y2), class_id=cls_id)
        for x1, y1, x2, y2, score, cls_id in pred_rows
        if score >= threshold and x2 > x1 and y2 > y1
    )


def _run_model(model: YOLO, image_path: Path, args: argparse.Namespace) -> List[PredBox]:
    results = model.predict(
        source=str(image_path),
        imgsz=args.imgsz,
        conf=args.predict_conf,
        iou=0.7,
        max_det=args.max_det,
        device=args.device,
        verbose=False,
    )
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None:
        return []
    xyxy = boxes.xyxy.detach().cpu().tolist()
    confs = boxes.conf.detach().cpu().tolist()
    clss = boxes.cls.detach().cpu().tolist()
    out: List[PredBox] = []
    for box, score, cls_id in zip(xyxy, confs, clss):
        cls_int = int(cls_id)
        if cls_int != int(args.class_id):
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        out.append((x1, y1, x2, y2, float(score), cls_int))
    return out


def _best_iou(pred: PredBox, gt_boxes: Sequence[LabeledBox]) -> float:
    if not gt_boxes:
        return 0.0
    box = (pred[0], pred[1], pred[2], pred[3])
    return max(iou_xyxy(box, gt.box) for gt in gt_boxes)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _draw_overlay(
    image_path: Path,
    gt_rows: Sequence[MotBox],
    pred_rows: Sequence[PredBox],
    output_path: Path,
    threshold: float,
) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return
    height, width = image.shape[:2]
    for _, track_id, x, y, w, h, _, _, _ in gt_rows:
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        cv2.rectangle(image, (max(0, x1), max(0, y1)), (min(width - 1, x2), min(height - 1, y2)), (0, 255, 255), 1)
        cv2.putText(image, f"GT:{track_id}", (max(0, x1), max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for x1, y1, x2, y2, score, _ in pred_rows:
        if score < threshold:
            continue
        p1 = (max(0, int(round(x1))), max(0, int(round(y1))))
        p2 = (min(width - 1, int(round(x2))), min(height - 1, int(round(y2))))
        cv2.rectangle(image, p1, p2, (0, 0, 255), 1)
        cv2.putText(image, f"P:{score:.2f}", (p1[0], min(height - 2, p2[1] + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    gt_by_frame = _load_gt(args.gt)
    images = _list_images(args.image_dir)
    frames = _select_frames(images, args.frames, args.max_frames)
    if not frames:
        raise RuntimeError("No frames selected")

    model = YOLO(str(args.weights.expanduser().resolve()))
    pred_by_frame: Dict[int, List[PredBox]] = {}
    frame_rows: List[Dict[str, object]] = []
    pred_rows_flat: List[Dict[str, object]] = []

    for idx, frame in enumerate(frames, start=1):
        image_path = images[frame]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        preds = _run_model(model, image_path, args)
        pred_by_frame[frame] = preds
        gt_boxes = _gt_labeled(gt_by_frame.get(frame, []))
        frame_rows.append(
            {
                "frame": frame,
                "image_name": image_path.name,
                "n_gt": len(gt_boxes),
                "n_pred_ge_0_001": len(preds),
                "max_conf": max((pred[4] for pred in preds), default=0.0),
                "best_pred_gt_iou": max((_best_iou(pred, gt_boxes) for pred in preds), default=0.0),
                "width": width,
                "height": height,
            }
        )
        for det_idx, pred in enumerate(preds):
            x1, y1, x2, y2, score, cls_id = pred
            pred_rows_flat.append(
                {
                    "frame": frame,
                    "det_idx": det_idx,
                    "x1": f"{x1:.3f}",
                    "y1": f"{y1:.3f}",
                    "x2": f"{x2:.3f}",
                    "y2": f"{y2:.3f}",
                    "score": f"{score:.6f}",
                    "class_id": cls_id,
                    "best_iou_to_gt": f"{_best_iou(pred, gt_boxes):.6f}",
                }
            )
        if idx % 100 == 0:
            print(f"processed={idx}/{len(frames)}")

    threshold_rows: List[Dict[str, object]] = []
    for threshold in args.thresholds:
        n_gt = tp = fp = fn = 0
        n_pred = 0
        for frame in frames:
            image_path = images[frame]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            gt_boxes = _gt_labeled(gt_by_frame.get(frame, []))
            preds = _pred_scored(pred_by_frame.get(frame, []), threshold)
            metrics = compute_count_metrics(
                gt_boxes,
                preds,
                image_width=width,
                image_height=height,
                iou_thres=args.iou_thres,
                score_thres=threshold,
                small_area_ratio=0.01,
                large_area_ratio=0.05,
                require_class_match=False,
            )["overall"]
            n_gt += metrics.n_gt
            tp += metrics.tp
            fp += metrics.fp
            fn += metrics.fn
            n_pred += len(preds)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        threshold_rows.append(
            {
                "threshold": f"{threshold:.6f}",
                "frames": len(frames),
                "n_gt": n_gt,
                "n_pred": n_pred,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": f"{precision:.6f}",
                "recall": f"{recall:.6f}",
                "f1": f"{f1:.6f}",
            }
        )

    overlay_frames = args.overlay_frames or [1, 50, 100, 200, 300, 500]
    for threshold in [0.01, 0.25]:
        for frame in overlay_frames:
            if frame not in images:
                continue
            _draw_overlay(
                images[frame],
                gt_by_frame.get(frame, []),
                pred_by_frame.get(frame, []),
                output_dir / "overlays" / f"conf_{threshold:.2f}" / images[frame].name,
                threshold,
            )

    _write_csv(
        output_dir / "frame_prediction_summary.csv",
        frame_rows,
        ["frame", "image_name", "n_gt", "n_pred_ge_0_001", "max_conf", "best_pred_gt_iou", "width", "height"],
    )
    _write_csv(
        output_dir / "prediction_detail.csv",
        pred_rows_flat,
        ["frame", "det_idx", "x1", "y1", "x2", "y2", "score", "class_id", "best_iou_to_gt"],
    )
    _write_csv(
        output_dir / "threshold_sweep.csv",
        threshold_rows,
        ["threshold", "frames", "n_gt", "n_pred", "tp", "fp", "fn", "precision", "recall", "f1"],
    )
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print("=" * 96)
    print(f"frames={len(frames)}")
    print(f"saved: {output_dir}")
    print("=" * 96)


if __name__ == "__main__":
    main()
