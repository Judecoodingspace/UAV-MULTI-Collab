#!/usr/bin/env python3
"""
Evaluate saved detection detail CSVs against GT with scale-aware metrics.

Compared with eval_phase2_car_with_gt.py, this script keeps the same final
bbox/class/confidence task output but reports separate small/medium/large
target buckets. The bucket thresholds are area ratios in the evaluated image
coordinate system.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.scale_aware_metrics import (  # noqa: E402
    ALL_BUCKETS,
    LabeledBox,
    ScoredBox,
    bucket_for_box,
    compute_count_metrics,
    finite_or_blank,
    iou_xyxy,
    safe_div,
)


COMMON_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class ImageGt:
    width: int
    height: int
    boxes: Tuple[LabeledBox, ...]


@dataclass(frozen=True)
class EvalSample:
    image_name: str
    width: int
    height: int
    gt_boxes: Tuple[LabeledBox, ...]
    pred_boxes: Tuple[ScoredBox, ...]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detection detail CSVs with scale-aware GT metrics.")
    gt_group = parser.add_mutually_exclusive_group(required=True)
    gt_group.add_argument("--gt-coco", type=Path, default=None, help="Ground-truth COCO json path.")
    gt_group.add_argument(
        "--gt-yolo-dir",
        type=Path,
        default=None,
        help="Ultralytics YOLO dataset root containing images/<split> and labels/<split>.",
    )
    detail_group = parser.add_mutually_exclusive_group(required=True)
    detail_group.add_argument("--detail-csv", type=Path, nargs="+", default=None, help="One or more detail CSVs.")
    detail_group.add_argument("--suite-root", type=Path, default=None, help="Root to discover phase2_detail.csv files.")
    parser.add_argument("--pred-class-id", type=int, default=2, help="Predicted class id to evaluate.")
    parser.add_argument(
        "--pred-class-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of predicted class ids to merge into the target semantic for evaluation.",
    )
    parser.add_argument("--gt-category-id", type=int, default=1, help="GT class/category id to evaluate.")
    parser.add_argument(
        "--require-class-match",
        action="store_true",
        help=(
            "Require matched GT/pred class ids to be numerically equal. By default the script treats "
            "--gt-category-id and --pred-class-id as the same target semantic even when their ids differ."
        ),
    )
    parser.add_argument("--gt-split", type=str, default="train", help="YOLO split under images/ and labels/.")
    parser.add_argument("--gt-image-dir", type=Path, default=None, help="Optional YOLO image directory override.")
    parser.add_argument("--iou-thres", type=float, default=0.5, help="IoU threshold for matching.")
    parser.add_argument("--score-thres", type=float, default=0.25, help="Score threshold for count metrics.")
    parser.add_argument(
        "--small-area-ratio",
        type=float,
        default=0.01,
        help="GT area/image area below this is small. Default: 0.01.",
    )
    parser.add_argument(
        "--large-area-ratio",
        type=float,
        default=0.05,
        help="GT area/image area at or above this is large. Default: 0.05.",
    )
    parser.add_argument(
        "--candidate-json-column",
        type=str,
        default="candidate_detections_json",
        help="CSV column containing serialized detection JSON.",
    )
    parser.add_argument("--output-csv", type=Path, required=True, help="Output CSV path.")
    return parser.parse_args()


def _xywh_to_xyxy(bbox_xywh: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return x, y, x + w, y + h


def _cxcywh_norm_to_xyxy(
    bbox_cxcywh: Sequence[float],
    *,
    width: int,
    height: int,
) -> Tuple[float, float, float, float]:
    cx, cy, bw, bh = [float(v) for v in bbox_cxcywh]
    abs_w = bw * float(width)
    abs_h = bh * float(height)
    x1 = cx * float(width) - abs_w / 2.0
    y1 = cy * float(height) - abs_h / 2.0
    return x1, y1, x1 + abs_w, y1 + abs_h


def _read_image_size(image_path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    return int(width), int(height)


def _load_gt_from_coco(path: Path, category_id: int) -> Dict[str, ImageGt]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    image_meta: Dict[int, tuple[str, int, int]] = {}
    for item in payload.get("images", []):
        image_id = int(item["id"])
        image_name = Path(str(item["file_name"])).name
        width = int(item.get("width", 0) or 0)
        height = int(item.get("height", 0) or 0)
        image_meta[image_id] = (image_name, width, height)

    boxes_by_name: Dict[str, List[LabeledBox]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        if int(ann.get("category_id", -1)) != int(category_id):
            continue
        image_id = int(ann["image_id"])
        if image_id not in image_meta:
            continue
        image_name, _, _ = image_meta[image_id]
        boxes_by_name[image_name].append(LabeledBox(box=_xywh_to_xyxy(ann["bbox"]), class_id=category_id))

    out: Dict[str, ImageGt] = {}
    for _, (image_name, width, height) in image_meta.items():
        out[image_name] = ImageGt(
            width=width,
            height=height,
            boxes=tuple(boxes_by_name.get(image_name, [])),
        )
    return out


def _list_images_by_name(image_dir: Path) -> Dict[str, Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"YOLO image directory not found: {image_dir}")
    return {
        child.name: child
        for child in sorted(image_dir.iterdir())
        if child.is_file() and child.suffix.lower() in COMMON_IMAGE_EXTS
    }


def _load_gt_from_yolo(
    dataset_root: Path,
    *,
    category_id: int,
    split: str,
    image_dir_override: Path | None,
) -> Dict[str, ImageGt]:
    root = dataset_root.expanduser().resolve()
    image_dir = image_dir_override.expanduser().resolve() if image_dir_override else root / "images" / split
    label_dir = root / "labels" / split
    if not label_dir.is_dir():
        raise FileNotFoundError(f"YOLO label directory not found: {label_dir}")

    image_paths = _list_images_by_name(image_dir)
    image_name_by_stem: Dict[str, str] = {}
    for image_name in image_paths:
        stem = Path(image_name).stem
        if stem in image_name_by_stem:
            raise RuntimeError(f"Duplicate image stem in {image_dir}: {stem}")
        image_name_by_stem[stem] = image_name

    boxes_by_name: Dict[str, List[LabeledBox]] = {name: [] for name in image_paths}
    size_by_name: Dict[str, tuple[int, int]] = {}
    for image_name, image_path in image_paths.items():
        size_by_name[image_name] = _read_image_size(image_path)

    for label_path in sorted(label_dir.glob("*.txt")):
        image_name = image_name_by_stem.get(label_path.stem)
        if image_name is None:
            raise FileNotFoundError(f"No image found for label file: {label_path}")
        width, height = size_by_name[image_name]
        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for raw_line in text.splitlines():
            fields = raw_line.strip().split()
            if len(fields) < 5:
                raise RuntimeError(f"Malformed YOLO label line in {label_path}: {raw_line!r}")
            cls_id = int(float(fields[0]))
            if cls_id != int(category_id):
                continue
            boxes_by_name[image_name].append(
                LabeledBox(
                    box=_cxcywh_norm_to_xyxy(fields[1:5], width=width, height=height),
                    class_id=category_id,
                )
            )

    return {
        image_name: ImageGt(width=width, height=height, boxes=tuple(boxes_by_name[image_name]))
        for image_name, (width, height) in size_by_name.items()
    }


def _resolve_detail_csvs(args: argparse.Namespace) -> List[Path]:
    if args.detail_csv:
        paths = [path.expanduser().resolve() for path in args.detail_csv]
    else:
        root = args.suite_root.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"suite_root not found: {root}")
        paths = [path.resolve() for path in sorted(root.rglob("phase2_detail.csv")) if "_analysis" not in path.parts]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing detail CSVs: {missing}")
    if not paths:
        raise RuntimeError("No detail CSV files found.")
    return paths


def _load_detail_rows(paths: Sequence[Path]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                row["_source_csv"] = str(path)
                out.append(row)
    return out


def _parse_int(value: str, default: int) -> int:
    try:
        if value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _scale_box(
    box: Tuple[float, float, float, float],
    *,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> Tuple[float, float, float, float]:
    if src_width <= 0 or src_height <= 0 or (src_width == dst_width and src_height == dst_height):
        return box
    sx = float(dst_width) / float(src_width)
    sy = float(dst_height) / float(src_height)
    x1, y1, x2, y2 = box
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def _scale_gt(gt: ImageGt, *, dst_width: int, dst_height: int) -> Tuple[LabeledBox, ...]:
    return tuple(
        LabeledBox(
            box=_scale_box(
                item.box,
                src_width=gt.width,
                src_height=gt.height,
                dst_width=dst_width,
                dst_height=dst_height,
            ),
            class_id=item.class_id,
        )
        for item in gt.boxes
    )


def _resolve_pred_class_ids(args: argparse.Namespace) -> set[int]:
    values = args.pred_class_ids if args.pred_class_ids is not None else [args.pred_class_id]
    return {int(value) for value in values}


def _parse_predictions(row: Dict[str, str], *, column: str, pred_class_ids: set[int]) -> Tuple[ScoredBox, ...]:
    text = row.get(column, "")
    if not text:
        return ()
    payload = json.loads(text)
    boxes = payload.get("boxes_xyxy", [])
    scores = payload.get("scores", [])
    classes = payload.get("classes", [])
    out: List[ScoredBox] = []
    for box, score, cls_id in zip(boxes, scores, classes):
        cls_id = int(cls_id)
        if cls_id not in pred_class_ids:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(ScoredBox(score=float(score), box=(x1, y1, x2, y2), class_id=cls_id))
    return tuple(out)


def _sample_key(row: Dict[str, str]) -> Tuple[str, str, str, str]:
    return (
        str(row.get("sender_device_id") or row.get("device") or ""),
        str(row.get("network_profile") or "none"),
        str(row.get("action_id") or row.get("representation_id") or ""),
        str(row.get("action_name") or row.get("representation_name") or ""),
    )


def _class_matches(gt: LabeledBox, pred: ScoredBox, *, require_class_match: bool) -> bool:
    if not require_class_match:
        return True
    if gt.class_id is None or pred.class_id is None:
        return True
    return int(gt.class_id) == int(pred.class_id)


def _dataset_ap50(
    samples: Sequence[EvalSample],
    *,
    bucket_name: str,
    iou_thres: float,
    small_area_ratio: float,
    large_area_ratio: float,
    require_class_match: bool,
) -> float:
    bucket = None if bucket_name == "overall" else bucket_name
    target_indices: List[set[int]] = []
    ignored_indices: List[set[int]] = []
    total_gt = 0
    for sample in samples:
        target: set[int] = set()
        ignored: set[int] = set()
        for idx, gt in enumerate(sample.gt_boxes):
            if bucket is None:
                target.add(idx)
                continue
            gt_bucket = bucket_for_box(
                gt.box,
                image_width=sample.width,
                image_height=sample.height,
                small_area_ratio=small_area_ratio,
                large_area_ratio=large_area_ratio,
            )
            if gt_bucket == bucket:
                target.add(idx)
            else:
                ignored.add(idx)
        target_indices.append(target)
        ignored_indices.append(ignored)
        total_gt += len(target)
    if total_gt == 0:
        return float("nan")

    detections: List[tuple[float, int, ScoredBox]] = []
    for sample_idx, sample in enumerate(samples):
        for pred in sample.pred_boxes:
            detections.append((float(pred.score), sample_idx, pred))
    detections.sort(key=lambda item: item[0], reverse=True)

    matched = [set() for _ in samples]
    tp_flags: List[int] = []
    fp_flags: List[int] = []
    for _, sample_idx, pred in detections:
        sample = samples[sample_idx]
        best_iou = 0.0
        best_idx = -1
        for idx in target_indices[sample_idx]:
            if idx in matched[sample_idx]:
                continue
            gt = sample.gt_boxes[idx]
            if not _class_matches(gt, pred, require_class_match=require_class_match):
                continue
            cur_iou = iou_xyxy(pred.box, gt.box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thres:
            matched[sample_idx].add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
            continue

        ignored_match = False
        for idx in ignored_indices[sample_idx]:
            gt = sample.gt_boxes[idx]
            if _class_matches(gt, pred, require_class_match=require_class_match) and iou_xyxy(pred.box, gt.box) >= iou_thres:
                ignored_match = True
                break
        if ignored_match:
            continue
        tp_flags.append(0)
        fp_flags.append(1)

    if not tp_flags:
        return 0.0

    cum_tp: List[float] = []
    cum_fp: List[float] = []
    tp_total = 0
    fp_total = 0
    for tp, fp in zip(tp_flags, fp_flags):
        tp_total += tp
        fp_total += fp
        cum_tp.append(float(tp_total))
        cum_fp.append(float(fp_total))

    recalls = [value / float(total_gt) for value in cum_tp]
    precisions = [cum_tp[idx] / max(cum_tp[idx] + cum_fp[idx], 1e-12) for idx in range(len(cum_tp))]
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    ap = 0.0
    for idx in range(1, len(mrec)):
        if mrec[idx] != mrec[idx - 1]:
            ap += (mrec[idx] - mrec[idx - 1]) * mpre[idx]
    return ap


def _aggregate_samples(
    samples: Sequence[EvalSample],
    *,
    iou_thres: float,
    score_thres: float,
    small_area_ratio: float,
    large_area_ratio: float,
    require_class_match: bool,
) -> Dict[str, Any]:
    counts = {
        bucket: {"n_gt": 0, "tp": 0, "fp": 0, "fn": 0}
        for bucket in ALL_BUCKETS
    }
    for sample in samples:
        metrics = compute_count_metrics(
            sample.gt_boxes,
            sample.pred_boxes,
            image_width=sample.width,
            image_height=sample.height,
            iou_thres=iou_thres,
            score_thres=score_thres,
            small_area_ratio=small_area_ratio,
            large_area_ratio=large_area_ratio,
            require_class_match=require_class_match,
        )
        for bucket in ALL_BUCKETS:
            counts[bucket]["n_gt"] += metrics[bucket].n_gt
            counts[bucket]["tp"] += metrics[bucket].tp
            counts[bucket]["fp"] += metrics[bucket].fp
            counts[bucket]["fn"] += metrics[bucket].fn

    unique_sizes = sorted({(sample.height, sample.width) for sample in samples})
    if len(unique_sizes) == 1:
        img_h, img_w = unique_sizes[0]
        resolution = f"{img_h}x{img_w}"
    else:
        img_h, img_w, resolution = "", "", ""
    flat: Dict[str, Any] = {
        "n_samples": len(samples),
        "img_h": img_h,
        "img_w": img_w,
        "resolution": resolution,
    }
    for bucket in ALL_BUCKETS:
        tp = counts[bucket]["tp"]
        fp = counts[bucket]["fp"]
        fn = counts[bucket]["fn"]
        precision = safe_div(float(tp), float(tp + fp))
        recall = safe_div(float(tp), float(tp + fn))
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        suffix = "" if bucket == "overall" else f"_{bucket}"
        flat[f"n_gt{suffix}"] = counts[bucket]["n_gt"]
        flat[f"tp{suffix}"] = tp
        flat[f"fp{suffix}"] = fp
        flat[f"fn{suffix}"] = fn
        flat[f"precision{suffix}"] = precision
        flat[f"recall{suffix}"] = recall
        flat[f"f1{suffix}"] = f1
        flat[f"ap50{suffix}"] = _dataset_ap50(
            samples,
            bucket_name=bucket,
            iou_thres=iou_thres,
            small_area_ratio=small_area_ratio,
            large_area_ratio=large_area_ratio,
            require_class_match=require_class_match,
        )
    return flat


def _output_fields() -> List[str]:
    fields = [
        "sender_device_id",
        "network_profile",
        "action_id",
        "action_name",
        "resolution",
        "img_h",
        "img_w",
        "n_samples",
    ]
    for bucket in ALL_BUCKETS:
        suffix = "" if bucket == "overall" else f"_{bucket}"
        fields.extend(
            [
                f"n_gt{suffix}",
                f"tp{suffix}",
                f"fp{suffix}",
                f"fn{suffix}",
                f"precision{suffix}",
                f"recall{suffix}",
                f"f1{suffix}",
                f"ap50{suffix}",
            ]
        )
    fields.extend(["score_thres", "iou_thres", "small_area_ratio", "large_area_ratio"])
    return fields


def main() -> None:
    args = _parse_args()
    if args.small_area_ratio <= 0.0 or args.large_area_ratio <= args.small_area_ratio:
        raise ValueError("--large-area-ratio must be greater than --small-area-ratio, and both must be positive.")

    if args.gt_coco is not None:
        gt_by_name = _load_gt_from_coco(args.gt_coco.expanduser().resolve(), args.gt_category_id)
    else:
        gt_by_name = _load_gt_from_yolo(
            args.gt_yolo_dir,
            category_id=args.gt_category_id,
            split=args.gt_split,
            image_dir_override=args.gt_image_dir,
        )
    pred_class_ids = _resolve_pred_class_ids(args)

    detail_paths = _resolve_detail_csvs(args)
    rows = _load_detail_rows(detail_paths)
    grouped: Dict[Tuple[str, str, str, str], List[EvalSample]] = defaultdict(list)
    skipped_missing_gt = 0
    for row in rows:
        image_name = Path(str(row.get("image_name", ""))).name
        gt = gt_by_name.get(image_name)
        if gt is None:
            skipped_missing_gt += 1
            continue
        pred_width = _parse_int(str(row.get("img_w", "")), gt.width)
        pred_height = _parse_int(str(row.get("img_h", "")), gt.height)
        gt_boxes = _scale_gt(gt, dst_width=pred_width, dst_height=pred_height)
        pred_boxes = _parse_predictions(row, column=args.candidate_json_column, pred_class_ids=pred_class_ids)
        grouped[_sample_key(row)].append(
            EvalSample(
                image_name=image_name,
                width=pred_width,
                height=pred_height,
                gt_boxes=gt_boxes,
                pred_boxes=pred_boxes,
            )
        )

    output_rows: List[Dict[str, str]] = []
    for key in sorted(grouped):
        sender_device_id, network_profile, action_id, action_name = key
        metrics = _aggregate_samples(
            grouped[key],
            iou_thres=args.iou_thres,
            score_thres=args.score_thres,
            small_area_ratio=args.small_area_ratio,
            large_area_ratio=args.large_area_ratio,
            require_class_match=args.require_class_match,
        )
        row: Dict[str, Any] = {
            "sender_device_id": sender_device_id,
            "network_profile": network_profile,
            "action_id": action_id,
            "action_name": action_name,
            **metrics,
            "score_thres": args.score_thres,
            "iou_thres": args.iou_thres,
            "small_area_ratio": args.small_area_ratio,
            "large_area_ratio": args.large_area_ratio,
        }
        output_rows.append({field: finite_or_blank(row.get(field, "")) for field in _output_fields()})

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_output_fields())
        writer.writeheader()
        writer.writerows(output_rows)

    print("=" * 96)
    print(f"detail_csv_count={len(detail_paths)} | input_rows={len(rows)} | output_rows={len(output_rows)}")
    print(f"skipped_missing_gt={skipped_missing_gt}")
    print(f"saved: {args.output_csv.resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
