#!/usr/bin/env python3
"""Budget-constrained DroneVehicle semantic-fusion gain prediction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.scale_aware_metrics import LabeledBox, ScoredBox, compute_count_metrics  # noqa: E402


ACTION_NONE = "none"
ACTION_B2 = "B2_RECALL"
ACTION_B3 = "B3_TUNED"
TARGET_ACTIONS = (ACTION_B2, ACTION_B3)
ACTION_CLASSES = (ACTION_NONE, ACTION_B2, ACTION_B3)
COMMON_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DEFAULT_BACKEND_ROOT = (
    REPO_ROOT
    / "outputs"
    / "backend_review"
    / "20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned"
)
DEFAULT_GT_YOLO_DIR = REPO_ROOT / "data" / "dronevehicle_yolo"
DEFAULT_LATENT_CACHE = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260507_004_dronevehicle_predictor_transfer_n300_latent"
    / "yolo_latent_features.csv"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300"
)
DEFAULT_FRACTIONS = (0.05, 0.10, 0.20, 0.40)
DEFAULT_SEEDS = (11, 23, 37, 51, 73)
DEFAULT_BUDGETS = (0.30, 0.40, 0.50, 0.60, 0.70)
DEFAULT_ALPHAS = (0.1, 1.0, 10.0, 100.0)
SCORE_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
SCORE_BANDS = (
    (0.00, 0.10, "score_band_000_010"),
    (0.10, 0.25, "score_band_010_025"),
    (0.25, 0.50, "score_band_025_050"),
    (0.50, 0.75, "score_band_050_075"),
    (0.75, 1.01, "score_band_075_100"),
)
GRID_SIZE = 4
HYBRID_IMAGE_FEATURES = (
    "img_brightness_mean",
    "img_contrast_p95_p05",
    "img_laplacian_log",
    "img_edge_density",
    "img_dark_pixel_fraction",
    "img_haze_proxy",
)


@dataclass(frozen=True)
class ImageGt:
    width: int
    height: int
    boxes: Tuple[LabeledBox, ...]


@dataclass(frozen=True)
class Sample:
    image_name: str
    features: Dict[str, float]
    utility_by_action: Dict[str, float]
    oracle_action: str
    oracle_utility: float
    label_fields: Dict[str, float]


@dataclass(frozen=True)
class RidgeModel:
    feature_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    weights_by_action: Dict[str, np.ndarray]


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    validation_mean_utility: float
    validation_trigger_rate: float
    validation_false_trigger_rate: float
    threshold_policy: str
    constraint_satisfied: bool
    constraint_fallback: bool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DroneVehicle budgeted gain prediction.")
    parser.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND_ROOT)
    parser.add_argument("--scenario", type=str, default="clean")
    parser.add_argument("--gt-yolo-dir", type=Path, default=DEFAULT_GT_YOLO_DIR)
    parser.add_argument("--gt-split", type=str, default="val")
    parser.add_argument("--gt-category-id", type=int, default=0)
    parser.add_argument("--pred-class-ids", type=int, nargs="+", default=[3, 4, 5, 8])
    parser.add_argument("--latent-cache-csv", type=Path, default=DEFAULT_LATENT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fractions", type=float, nargs="+", default=list(DEFAULT_FRACTIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--budgets", type=float, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--feature-groups", nargs="+", default=["V", "D", "H"], choices=["V", "D", "H", "HC"])
    parser.add_argument("--ridge-alpha-grid", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--max-false-trigger-rate", type=float, default=0.35)
    parser.add_argument("--latent-top-k", type=int, default=32)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.5)
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument("--score-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.5)
    parser.add_argument("--small-area-ratio", type=float, default=0.01)
    parser.add_argument("--large-area-ratio", type=float, default=0.05)
    return parser.parse_args()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(value) for key, value in row.items()})


def _list_images_by_name(image_dir: Path) -> Dict[str, Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"YOLO image directory not found: {image_dir}")
    return {
        child.name: child
        for child in sorted(image_dir.iterdir())
        if child.is_file() and child.suffix.lower() in COMMON_IMAGE_EXTS
    }


def _read_image_size(path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
    return int(width), int(height)


def _cxcywh_norm_to_xyxy(values: Sequence[str], *, width: int, height: int) -> Tuple[float, float, float, float]:
    cx, cy, bw, bh = [float(v) for v in values]
    abs_w = bw * float(width)
    abs_h = bh * float(height)
    x1 = cx * float(width) - abs_w / 2.0
    y1 = cy * float(height) - abs_h / 2.0
    return x1, y1, x1 + abs_w, y1 + abs_h


def _load_gt_from_yolo(dataset_root: Path, *, split: str, category_id: int) -> Dict[str, ImageGt]:
    root = dataset_root.expanduser().resolve()
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    if not label_dir.is_dir():
        raise FileNotFoundError(f"YOLO label directory not found: {label_dir}")
    image_paths = _list_images_by_name(image_dir)
    stem_to_name: Dict[str, str] = {}
    for image_name in image_paths:
        stem = Path(image_name).stem
        if stem in stem_to_name:
            raise RuntimeError(f"Duplicate image stem in {image_dir}: {stem}")
        stem_to_name[stem] = image_name
    sizes = {name: _read_image_size(path) for name, path in image_paths.items()}
    boxes_by_name: Dict[str, List[LabeledBox]] = {name: [] for name in image_paths}
    for label_path in sorted(label_dir.glob("*.txt")):
        image_name = stem_to_name.get(label_path.stem)
        if image_name is None:
            raise FileNotFoundError(f"No image found for label file: {label_path}")
        width, height = sizes[image_name]
        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for line in text.splitlines():
            fields = line.strip().split()
            if len(fields) < 5:
                raise RuntimeError(f"Malformed YOLO label line in {label_path}: {line!r}")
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
        name: ImageGt(width=width, height=height, boxes=tuple(boxes_by_name[name]))
        for name, (width, height) in sizes.items()
    }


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


def _parse_detection_payload(text: str, *, pred_class_ids: set[int]) -> Tuple[ScoredBox, ...]:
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


def _stats(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "std": float(arr.std()),
    }


def _quantile_features(prefix: str, values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {f"{prefix}_q{int(q * 100):02d}": 0.0 for q in SCORE_QUANTILES}
    arr = np.asarray(values, dtype=float)
    return {
        f"{prefix}_q{int(q * 100):02d}": float(np.quantile(arr, q))
        for q in SCORE_QUANTILES
    }


def _box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_center(box: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _grid_density_features(
    *,
    prefix: str,
    preds: Sequence[ScoredBox],
    width: int,
    height: int,
    grid_size: int = GRID_SIZE,
) -> Dict[str, float]:
    cell_count = max(1, int(grid_size) * int(grid_size))
    if not preds:
        return {
            f"{prefix}_grid_occupied_cells": 0.0,
            f"{prefix}_grid_occupied_fraction": 0.0,
            f"{prefix}_grid_max_cell_count": 0.0,
            f"{prefix}_grid_max_cell_fraction": 0.0,
            f"{prefix}_grid_entropy": 0.0,
        }

    counts = np.zeros((int(grid_size), int(grid_size)), dtype=float)
    for item in preds:
        cx, cy = _box_center(item.box)
        col = min(max(int(cx / max(float(width), 1.0) * grid_size), 0), grid_size - 1)
        row = min(max(int(cy / max(float(height), 1.0) * grid_size), 0), grid_size - 1)
        counts[row, col] += 1.0

    flat = counts.reshape(-1)
    total = float(flat.sum())
    occupied = float((flat > 0.0).sum())
    probs = flat[flat > 0.0] / max(total, 1.0)
    entropy = -float(np.sum(probs * np.log(probs))) / max(math.log(float(cell_count)), 1e-9)
    return {
        f"{prefix}_grid_occupied_cells": occupied,
        f"{prefix}_grid_occupied_fraction": occupied / float(cell_count),
        f"{prefix}_grid_max_cell_count": float(flat.max()),
        f"{prefix}_grid_max_cell_fraction": float(flat.max()) / max(total, 1.0),
        f"{prefix}_grid_entropy": entropy,
    }


def _detection_features(
    *,
    prefix: str,
    row: Mapping[str, str],
    pred_class_ids: set[int],
    score_thres: float,
    small_area_ratio: float,
) -> Dict[str, float]:
    width = max(_safe_int(row.get("img_w"), 1), 1)
    height = max(_safe_int(row.get("img_h"), 1), 1)
    image_area = float(width * height)
    preds = _parse_detection_payload(row.get("candidate_detections_json", ""), pred_class_ids=pred_class_ids)
    scores = [float(item.score) for item in preds]
    areas = [_box_area(item.box) / image_area for item in preds]
    low_scores = [score for score in scores if score < score_thres]
    score_stats = _stats(scores)
    low_score_stats = _stats(low_scores)
    area_stats = _stats(areas)
    small_count = sum(1 for area in areas if area < small_area_ratio)
    features = {
        f"{prefix}_num_det": float(len(preds)),
        f"{prefix}_payload_bytes": _safe_float(row.get("transmission_payload_bytes")),
        f"{prefix}_latency_ms": _safe_float(row.get("e2e_total_ms")),
        f"{prefix}_score_mean": score_stats["mean"],
        f"{prefix}_score_max": score_stats["max"],
        f"{prefix}_score_min": score_stats["min"],
        f"{prefix}_score_std": score_stats["std"],
        f"{prefix}_low_conf_count": float(len(low_scores)),
        f"{prefix}_low_conf_score_mean": low_score_stats["mean"],
        f"{prefix}_area_ratio_mean": area_stats["mean"],
        f"{prefix}_area_ratio_max": area_stats["max"],
        f"{prefix}_area_ratio_std": area_stats["std"],
        f"{prefix}_small_pred_count": float(small_count),
        f"{prefix}_small_pred_fraction": float(small_count) / float(len(preds)) if preds else 0.0,
        f"{prefix}_box_density_per_mpix": float(len(preds)) / max(image_area / 1_000_000.0, 1e-9),
    }
    features.update(_quantile_features(f"{prefix}_score", scores))
    features.update(_quantile_features(f"{prefix}_area_ratio", areas))
    for low, high, name in SCORE_BANDS:
        count = sum(1 for score in scores if low <= score < high)
        features[f"{prefix}_{name}_count"] = float(count)
        features[f"{prefix}_{name}_fraction"] = float(count) / float(len(scores)) if scores else 0.0
    features.update(_grid_density_features(prefix=prefix, preds=preds, width=width, height=height))
    return features


def _image_quality_features(*, image_path: Path, img_w: int, img_h: int) -> Dict[str, float]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image for quality features: {image_path}")
    resized = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    resized_f = resized.astype(np.float32) / 255.0
    dark_channel = np.min(resized_f, axis=2)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 50, 150)
    brightness_std = float(gray_f.std())
    dark_channel_mean = float(dark_channel.mean())
    edge_density = float((edges > 0).mean())
    return {
        "img_brightness_mean": float(gray_f.mean()),
        "img_brightness_std": brightness_std,
        "img_contrast_p95_p05": float(np.percentile(gray_f, 95) - np.percentile(gray_f, 5)),
        "img_laplacian_var": laplacian_var,
        "img_laplacian_log": float(math.log1p(max(laplacian_var, 0.0))),
        "img_edge_density": edge_density,
        "img_saturation_mean": float(saturation.mean()),
        "img_saturation_std": float(saturation.std()),
        "img_value_mean": float(value.mean()),
        "img_value_std": float(value.std()),
        "img_dark_channel_mean": dark_channel_mean,
        "img_dark_channel_p90": float(np.percentile(dark_channel, 90)),
        "img_black_pixel_fraction": float((gray < 20).mean()),
        "img_dark_pixel_fraction": float((gray < 50).mean()),
        "img_bright_pixel_fraction": float((gray > 220).mean()),
        "img_haze_proxy": dark_channel_mean / max(brightness_std + edge_density, 1e-6),
        "img_occlusion_proxy": float((gray < 30).mean()) * max(0.0, 1.0 - edge_density),
    }


def _load_latent_cache(path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    if not path.is_file():
        return {}
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in _read_csv(path):
        scenario = str(row.get("scenario", ""))
        image_name = str(row.get("image_name", ""))
        if not scenario or not image_name:
            continue
        out[(scenario, image_name)] = {
            key: _safe_float(value)
            for key, value in row.items()
            if key.startswith("latent_")
        }
    return out


def _metric_fields_for_action(
    *,
    row: Mapping[str, str],
    gt: ImageGt,
    pred_class_ids: set[int],
    iou_thres: float,
    score_thres: float,
    small_area_ratio: float,
    large_area_ratio: float,
) -> Dict[str, float]:
    pred_width = max(_safe_int(row.get("img_w"), gt.width), 1)
    pred_height = max(_safe_int(row.get("img_h"), gt.height), 1)
    gt_boxes = _scale_gt(gt, dst_width=pred_width, dst_height=pred_height)
    pred_boxes = _parse_detection_payload(row.get("candidate_detections_json", ""), pred_class_ids=pred_class_ids)
    metrics = compute_count_metrics(
        gt_boxes,
        pred_boxes,
        image_width=pred_width,
        image_height=pred_height,
        iou_thres=iou_thres,
        score_thres=score_thres,
        small_area_ratio=small_area_ratio,
        large_area_ratio=large_area_ratio,
        require_class_match=False,
    )
    overall = metrics["overall"]
    small = metrics["small"]
    return {
        "precision": float(overall.precision),
        "recall": float(overall.recall),
        "f1": float(overall.f1),
        "small_recall": float(small.recall),
        "n_gt": float(overall.n_gt),
        "n_gt_small": float(small.n_gt),
        "latency_ms": _safe_float(row.get("e2e_total_ms")),
        "payload_bytes": _safe_float(row.get("transmission_payload_bytes")),
    }


def _load_action_rows(backend_root: Path, scenario: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    path = backend_root.expanduser().resolve() / scenario / "backend_review_detail.csv"
    if not path.is_file():
        flat_path = backend_root.expanduser().resolve() / "backend_review_detail.csv"
        if flat_path.is_file():
            path = flat_path
        else:
            raise FileNotFoundError(f"Missing backend detail CSV: {path}")
    aliases = {"B2": ACTION_B2, ACTION_B2: ACTION_B2, "B3": ACTION_B3, ACTION_B3: ACTION_B3}
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in _read_csv(path):
        action_id = aliases.get(str(row.get("action_id", "")), str(row.get("action_id", "")))
        if action_id not in {"B0", "B1", ACTION_B2, ACTION_B3}:
            continue
        row = dict(row)
        row["action_id"] = action_id
        out[(Path(str(row.get("image_name", ""))).name, action_id)] = row
    return out


def _oracle_action(utility_b2: float, utility_b3: float, *, min_utility: float) -> Tuple[str, float]:
    candidates = {ACTION_NONE: 0.0, ACTION_B2: utility_b2, ACTION_B3: utility_b3}
    action, utility = max(candidates.items(), key=lambda item: (item[1], item[0] == ACTION_NONE, item[0]))
    if utility <= min_utility:
        return ACTION_NONE, 0.0
    return action, utility


def build_samples(args: argparse.Namespace) -> List[Sample]:
    gt_by_name = _load_gt_from_yolo(args.gt_yolo_dir, split=args.gt_split, category_id=args.gt_category_id)
    image_dir = args.gt_yolo_dir.expanduser().resolve() / "images" / args.gt_split
    rows = _load_action_rows(args.backend_root, args.scenario)
    pred_class_ids = {int(value) for value in args.pred_class_ids}
    latent_cache = _load_latent_cache(args.latent_cache_csv.expanduser().resolve())
    image_names = sorted({name for name, action_id in rows if action_id == "B0"})
    if int(args.max_images) > 0:
        image_names = image_names[: int(args.max_images)]
    samples: List[Sample] = []
    for image_name in image_names:
        gt = gt_by_name.get(image_name)
        if gt is None:
            continue
        required = {(image_name, action_id) for action_id in ("B0", "B1", ACTION_B2, ACTION_B3)}
        if any(key not in rows for key in required):
            continue
        b0_row = rows[(image_name, "B0")]
        b1_row = rows[(image_name, "B1")]
        b2_row = rows[(image_name, ACTION_B2)]
        b3_row = rows[(image_name, ACTION_B3)]

        metric_kwargs = {
            "gt": gt,
            "pred_class_ids": pred_class_ids,
            "iou_thres": args.iou_thres,
            "score_thres": args.score_thres,
            "small_area_ratio": args.small_area_ratio,
            "large_area_ratio": args.large_area_ratio,
        }
        b0 = _metric_fields_for_action(row=b0_row, **metric_kwargs)
        b2 = _metric_fields_for_action(row=b2_row, **metric_kwargs)
        b3 = _metric_fields_for_action(row=b3_row, **metric_kwargs)

        delta_b2_precision = b2["precision"] - b0["precision"]
        delta_b2_recall = b2["recall"] - b0["recall"]
        delta_b2_small_recall = b2["small_recall"] - b0["small_recall"]
        delta_b2_f1 = b2["f1"] - b0["f1"]
        quality_b2 = 0.5 * delta_b2_recall + 0.5 * delta_b2_small_recall
        utility_b2 = (
            quality_b2
            - args.precision_penalty_weight * max(0.0, -delta_b2_precision)
            - args.lambda_latency * (b2["latency_ms"] - b0["latency_ms"])
            - args.lambda_payload * (b2["payload_bytes"] - b0["payload_bytes"])
        )

        delta_b3_precision = b3["precision"] - b0["precision"]
        delta_b3_recall = b3["recall"] - b0["recall"]
        delta_b3_small_recall = b3["small_recall"] - b0["small_recall"]
        delta_b3_f1 = b3["f1"] - b0["f1"]
        utility_b3 = (
            delta_b3_f1
            - args.precision_penalty_weight * max(0.0, -delta_b3_precision)
            - args.lambda_latency * (b3["latency_ms"] - b0["latency_ms"])
            - args.lambda_payload * (b3["payload_bytes"] - b0["payload_bytes"])
        )

        features: Dict[str, float] = {}
        features.update(
            _detection_features(
                prefix="b0",
                row=b0_row,
                pred_class_ids=pred_class_ids,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
            )
        )
        features.update(
            _detection_features(
                prefix="b1",
                row=b1_row,
                pred_class_ids=pred_class_ids,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
            )
        )
        features["proposal_extra_count"] = features["b1_num_det"] - features["b0_num_det"]
        features["proposal_count_ratio"] = features["b1_num_det"] / max(features["b0_num_det"], 1.0)
        features["proposal_payload_extra"] = features["b1_payload_bytes"] - features["b0_payload_bytes"]
        features["proposal_latency_extra"] = features["b1_latency_ms"] - features["b0_latency_ms"]
        features["proposal_low_conf_extra"] = features["b1_low_conf_count"] - features["b0_low_conf_count"]
        features["proposal_score_mean_delta"] = features["b1_score_mean"] - features["b0_score_mean"]
        features["proposal_small_fraction_delta"] = features["b1_small_pred_fraction"] - features["b0_small_pred_fraction"]
        for suffix in (
            "score_q10",
            "score_q25",
            "score_q50",
            "score_q75",
            "score_q90",
            "area_ratio_q10",
            "area_ratio_q25",
            "area_ratio_q50",
            "area_ratio_q75",
            "area_ratio_q90",
            "small_pred_count",
            "box_density_per_mpix",
            "grid_occupied_cells",
            "grid_occupied_fraction",
            "grid_max_cell_count",
            "grid_max_cell_fraction",
            "grid_entropy",
        ):
            features[f"proposal_{suffix}_delta"] = features.get(f"b1_{suffix}", 0.0) - features.get(f"b0_{suffix}", 0.0)
        for _, _, band_name in SCORE_BANDS:
            for measure in ("count", "fraction"):
                suffix = f"{band_name}_{measure}"
                features[f"proposal_{suffix}_delta"] = features.get(f"b1_{suffix}", 0.0) - features.get(
                    f"b0_{suffix}",
                    0.0,
                )
        features.update(
            _image_quality_features(
                image_path=image_dir / image_name,
                img_w=max(_safe_int(b0_row.get("img_w"), gt.width), 1),
                img_h=max(_safe_int(b0_row.get("img_h"), gt.height), 1),
            )
        )
        features.update(latent_cache.get((args.scenario, image_name), {}))

        oracle_action, oracle_utility = _oracle_action(utility_b2, utility_b3, min_utility=args.min_utility)
        samples.append(
            Sample(
                image_name=image_name,
                features=features,
                utility_by_action={ACTION_NONE: 0.0, ACTION_B2: utility_b2, ACTION_B3: utility_b3},
                oracle_action=oracle_action,
                oracle_utility=oracle_utility,
                label_fields={
                    "b0_precision": b0["precision"],
                    "b0_recall": b0["recall"],
                    "b0_f1": b0["f1"],
                    "b0_small_recall": b0["small_recall"],
                    "b2_delta_precision": delta_b2_precision,
                    "b2_delta_recall": delta_b2_recall,
                    "b2_delta_small_recall": delta_b2_small_recall,
                    "b2_delta_f1": delta_b2_f1,
                    "b2_true_utility": utility_b2,
                    "b3_delta_precision": delta_b3_precision,
                    "b3_delta_recall": delta_b3_recall,
                    "b3_delta_small_recall": delta_b3_small_recall,
                    "b3_delta_f1": delta_b3_f1,
                    "b3_true_utility": utility_b3,
                },
            )
        )
    if not samples:
        raise RuntimeError("No DroneVehicle samples were built.")
    return samples


def _select_top_latent_features(samples: Sequence[Sample], *, top_k: int) -> List[str]:
    latent_names = sorted({name for sample in samples for name in sample.features if name.startswith("latent_")})
    if int(top_k) <= 0 or not latent_names:
        return []
    scored: List[Tuple[float, str]] = []
    for name in latent_names:
        x = np.asarray([float(sample.features.get(name, 0.0)) for sample in samples], dtype=float)
        if float(x.std()) < 1e-9:
            continue
        best_corr = 0.0
        for action in TARGET_ACTIONS:
            y = np.asarray([float(sample.utility_by_action[action]) for sample in samples], dtype=float)
            if float(y.std()) < 1e-9:
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            if math.isfinite(corr):
                best_corr = max(best_corr, abs(corr))
        if best_corr > 0.0:
            scored.append((best_corr, name))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored[: int(top_k)]]


def feature_names_for_group(
    samples: Sequence[Sample],
    group: str,
    *,
    latent_top_k: int | None = None,
    latent_selection_samples: Sequence[Sample] | None = None,
) -> List[str]:
    all_names = sorted({name for sample in samples for name in sample.features})
    if group == "V":
        return [name for name in all_names if name.startswith("img_")]
    if group == "D":
        return [name for name in all_names if not name.startswith("img_") and not name.startswith("latent_")]
    if group == "H":
        return [
            name
            for name in all_names
            if (
                (not name.startswith("img_") and not name.startswith("latent_"))
                or name in HYBRID_IMAGE_FEATURES
                or name.startswith("latent_")
            )
        ]
    if group == "HC":
        selection_samples = list(latent_selection_samples if latent_selection_samples is not None else samples)
        selected_latent = set(_select_top_latent_features(selection_samples, top_k=int(latent_top_k or 0)))
        return [
            name
            for name in all_names
            if (
                (not name.startswith("img_") and not name.startswith("latent_"))
                or name in HYBRID_IMAGE_FEATURES
                or name in selected_latent
            )
        ]
    raise ValueError(f"Unknown feature group: {group}")


def train_ridge(samples: Sequence[Sample], *, feature_names: Sequence[str], alpha: float) -> RidgeModel:
    if not samples:
        raise RuntimeError("No samples for ridge training.")
    if not feature_names:
        raise RuntimeError("No features for ridge training.")
    x = np.asarray([[float(sample.features.get(name, 0.0)) for name in feature_names] for sample in samples], dtype=float)
    mean_x = x.mean(axis=0)
    std_x = x.std(axis=0)
    std_x[std_x < 1e-9] = 1.0
    x_norm = (x - mean_x) / std_x
    weights_by_action: Dict[str, np.ndarray] = {}
    alpha = max(float(alpha), 1e-12)
    for action in TARGET_ACTIONS:
        y = np.asarray([sample.utility_by_action[action] for sample in samples], dtype=float)
        y_mean = float(y.mean())
        y_centered = y - y_mean
        if x_norm.shape[0] < x_norm.shape[1]:
            kernel = x_norm @ x_norm.T
            dual = np.linalg.solve(kernel + alpha * np.eye(kernel.shape[0], dtype=float), y_centered)
            feature_weights = x_norm.T @ dual
        else:
            xtx = x_norm.T @ x_norm
            feature_weights = np.linalg.solve(
                xtx + alpha * np.eye(xtx.shape[0], dtype=float),
                x_norm.T @ y_centered,
            )
        weights_by_action[action] = np.concatenate([feature_weights, np.asarray([y_mean])])
    return RidgeModel(
        feature_names=tuple(feature_names),
        mean=mean_x,
        std=std_x,
        weights_by_action=weights_by_action,
    )


def predict_ridge(model: RidgeModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray([float(sample.features.get(name, 0.0)) for name in model.feature_names], dtype=float)
    x_norm = (x - model.mean) / model.std
    design = np.concatenate([x_norm, np.asarray([1.0])])
    return {action: float(design @ weights) for action, weights in model.weights_by_action.items()}


def select_from_scores(scores: Mapping[str, float], *, threshold: float) -> str:
    b2 = float(scores.get(ACTION_B2, float("-inf")))
    b3 = float(scores.get(ACTION_B3, float("-inf")))
    if max(b2, b3) <= float(threshold):
        return ACTION_NONE
    return ACTION_B2 if b2 >= b3 else ACTION_B3


def _policy_score(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    threshold: float,
) -> Tuple[float, float, float]:
    if not samples:
        return float("-inf"), 0.0, 0.0
    total = 0.0
    trigger_count = 0
    false_trigger_count = 0
    for sample in samples:
        selected = select_from_scores(predictions[sample.image_name], threshold=threshold)
        if selected != ACTION_NONE:
            trigger_count += 1
            if sample.utility_by_action[selected] <= 0.0:
                false_trigger_count += 1
        total += sample.utility_by_action[selected]
    n_samples = float(len(samples))
    return total / n_samples, trigger_count / n_samples, false_trigger_count / n_samples


def _threshold_candidates(predictions: Mapping[str, Mapping[str, float]], samples: Sequence[Sample]) -> List[float]:
    gains = [
        max(float(predictions[s.image_name].get(ACTION_B2, 0.0)), float(predictions[s.image_name].get(ACTION_B3, 0.0)))
        for s in samples
    ]
    if not gains:
        return [0.0]
    return sorted(set(gains + [0.0, min(gains) - 1e-9, max(gains) + 1e-9]))


def _select_threshold_details(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    budget: float,
    max_false_trigger_rate: float | None,
    threshold_policy: str,
) -> ThresholdSelection:
    if not samples:
        return ThresholdSelection(
            threshold=0.0,
            validation_mean_utility=float("nan"),
            validation_trigger_rate=float("nan"),
            validation_false_trigger_rate=float("nan"),
            threshold_policy=threshold_policy,
            constraint_satisfied=False,
            constraint_fallback=False,
        )

    best: ThresholdSelection | None = None
    for threshold in _threshold_candidates(predictions, samples):
        utility, trigger, false_trigger = _policy_score(samples, predictions, threshold=threshold)
        if trigger > float(budget) + 1e-12:
            continue
        if max_false_trigger_rate is not None and false_trigger > float(max_false_trigger_rate) + 1e-12:
            continue
        candidate = ThresholdSelection(
            threshold=float(threshold),
            validation_mean_utility=utility,
            validation_trigger_rate=trigger,
            validation_false_trigger_rate=false_trigger,
            threshold_policy=threshold_policy,
            constraint_satisfied=True,
            constraint_fallback=False,
        )
        if best is None or (
            candidate.validation_mean_utility,
            -candidate.validation_false_trigger_rate,
            -candidate.validation_trigger_rate,
        ) > (
            best.validation_mean_utility,
            -best.validation_false_trigger_rate,
            -best.validation_trigger_rate,
        ):
            best = candidate

    if best is not None:
        return best

    fallback = _select_threshold_details(
        samples,
        predictions,
        budget=budget,
        max_false_trigger_rate=None,
        threshold_policy=threshold_policy,
    )
    return ThresholdSelection(
        threshold=fallback.threshold,
        validation_mean_utility=fallback.validation_mean_utility,
        validation_trigger_rate=fallback.validation_trigger_rate,
        validation_false_trigger_rate=fallback.validation_false_trigger_rate,
        threshold_policy=threshold_policy,
        constraint_satisfied=False,
        constraint_fallback=True,
    )


def select_budget_threshold(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    budget: float,
) -> Tuple[float, float, float]:
    selection = _select_threshold_details(
        samples,
        predictions,
        budget=budget,
        max_false_trigger_rate=None,
        threshold_policy="budget_only",
    )
    return selection.threshold, selection.validation_mean_utility, selection.validation_trigger_rate


def select_false_trigger_constrained_threshold(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    budget: float,
    max_false_trigger_rate: float,
) -> ThresholdSelection:
    return _select_threshold_details(
        samples,
        predictions,
        budget=budget,
        max_false_trigger_rate=max_false_trigger_rate,
        threshold_policy="false_trigger_constrained",
    )


def _score_argmax_action(scores: Mapping[str, float]) -> Tuple[str, float]:
    b2 = float(scores.get(ACTION_B2, float("-inf")))
    b3 = float(scores.get(ACTION_B3, float("-inf")))
    return (ACTION_B2, b2) if b2 >= b3 else (ACTION_B3, b3)


def _hard_topk_selected_actions(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    budget: float,
) -> Dict[str, str]:
    max_triggers = int(math.floor(float(budget) * len(samples) + 1e-12))
    ranked: List[Tuple[float, str, str]] = []
    for sample in samples:
        action, score = _score_argmax_action(predictions[sample.image_name])
        if score > 0.0:
            ranked.append((score, sample.image_name, action))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = {image_name: action for _, image_name, action in ranked[:max_triggers]}
    return selected


def _hard_topk_score(
    samples: Sequence[Sample],
    predictions: Mapping[str, Mapping[str, float]],
    *,
    budget: float,
) -> Tuple[float, float, float]:
    if not samples:
        return float("-inf"), 0.0, 0.0
    selected = _hard_topk_selected_actions(samples, predictions, budget=budget)
    total = 0.0
    false_trigger_count = 0
    for sample in samples:
        action = selected.get(sample.image_name, ACTION_NONE)
        total += sample.utility_by_action[action]
        if action != ACTION_NONE and sample.utility_by_action[action] <= 0.0:
            false_trigger_count += 1
    n_samples = float(len(samples))
    return total / n_samples, len(selected) / n_samples, false_trigger_count / n_samples


def _fold_count(n_samples: int) -> int:
    if n_samples < 2:
        return 1
    if n_samples < 30:
        return 2
    if n_samples < 60:
        return 3
    return 5


def _oof_predictions(
    samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
    alpha: float,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    if len(samples) < 2:
        model = train_ridge(samples, feature_names=feature_names, alpha=alpha)
        return {sample.image_name: predict_ridge(model, sample) for sample in samples}
    k = _fold_count(len(samples))
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    folds = [shuffled[idx::k] for idx in range(k)]
    predictions: Dict[str, Dict[str, float]] = {}
    for fold_idx, validation_fold in enumerate(folds):
        if not validation_fold:
            continue
        validation_names = {sample.image_name for sample in validation_fold}
        train_fold = [sample for sample in shuffled if sample.image_name not in validation_names]
        if not train_fold:
            train_fold = list(validation_fold)
        model = train_ridge(train_fold, feature_names=feature_names, alpha=alpha)
        for sample in validation_fold:
            predictions[sample.image_name] = predict_ridge(model, sample)
    return predictions


def split_calibration_test(samples: Sequence[Sample], *, fraction: float, seed: int) -> Tuple[List[Sample], List[Sample]]:
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("Calibration fraction must be in (0, 1).")
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    calibration_count = max(1, int(round(len(shuffled) * float(fraction))))
    calibration_count = min(calibration_count, len(shuffled) - 1)
    return shuffled[:calibration_count], shuffled[calibration_count:]


def evaluate_policy_rows(
    samples: Sequence[Sample],
    *,
    predictions: Mapping[str, Mapping[str, float]] | None,
    threshold: float,
    policy_id: str,
    fraction: float,
    seed: int,
    budget: float,
    feature_group: str,
    threshold_policy: str = "baseline",
    constraint_satisfied: bool | str = "",
    constraint_fallback: bool | str = "",
    selected_latent_features: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    selected_latent_features = tuple(selected_latent_features or ())
    rows: List[Dict[str, Any]] = []
    for sample in samples:
        if policy_id == "always_none":
            selected = ACTION_NONE
            scores = {ACTION_B2: 0.0, ACTION_B3: 0.0}
        elif policy_id == "always_b2_recall":
            selected = ACTION_B2
            scores = {ACTION_B2: 1.0, ACTION_B3: 0.0}
        elif policy_id == "always_b3_tuned":
            selected = ACTION_B3
            scores = {ACTION_B2: 0.0, ACTION_B3: 1.0}
        elif policy_id == "oracle_per_image":
            selected = sample.oracle_action
            scores = {ACTION_B2: sample.utility_by_action[ACTION_B2], ACTION_B3: sample.utility_by_action[ACTION_B3]}
        elif policy_id == "oracle_top_budget":
            raise RuntimeError("oracle_top_budget is handled separately.")
        else:
            if predictions is None:
                raise RuntimeError(f"Predictions required for policy {policy_id}.")
            scores = dict(predictions[sample.image_name])
            selected = select_from_scores(scores, threshold=threshold)
        rows.append(
            {
                "calibration_fraction": float(fraction),
                "seed": int(seed),
                "budget": float(budget),
                "feature_group": feature_group,
                "policy_id": policy_id,
                "image_name": sample.image_name,
                "selected_action": selected,
                "oracle_action": sample.oracle_action,
                "selected_true_utility": sample.utility_by_action[selected],
                "oracle_utility": sample.oracle_utility,
                "regret": sample.oracle_utility - sample.utility_by_action[selected],
                "predicted_b2_utility": scores.get(ACTION_B2, ""),
                "predicted_b3_utility": scores.get(ACTION_B3, ""),
                "true_b2_utility": sample.utility_by_action[ACTION_B2],
                "true_b3_utility": sample.utility_by_action[ACTION_B3],
                "threshold": threshold,
                "threshold_policy": threshold_policy,
                "constraint_satisfied": constraint_satisfied,
                "constraint_fallback": constraint_fallback,
                "selected_latent_feature_count": len(selected_latent_features),
                "selected_latent_features_json": json.dumps(list(selected_latent_features)),
            }
        )
    return rows


def hard_topk_policy_rows(
    samples: Sequence[Sample],
    *,
    predictions: Mapping[str, Mapping[str, float]],
    policy_id: str,
    fraction: float,
    seed: int,
    budget: float,
    feature_group: str,
    selected_latent_features: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    selected_latent_features = tuple(selected_latent_features or ())
    selected_actions = _hard_topk_selected_actions(samples, predictions, budget=budget)
    rows: List[Dict[str, Any]] = []
    for sample in samples:
        scores = dict(predictions[sample.image_name])
        selected = selected_actions.get(sample.image_name, ACTION_NONE)
        rows.append(
            {
                "calibration_fraction": float(fraction),
                "seed": int(seed),
                "budget": float(budget),
                "feature_group": feature_group,
                "policy_id": policy_id,
                "image_name": sample.image_name,
                "selected_action": selected,
                "oracle_action": sample.oracle_action,
                "selected_true_utility": sample.utility_by_action[selected],
                "oracle_utility": sample.oracle_utility,
                "regret": sample.oracle_utility - sample.utility_by_action[selected],
                "predicted_b2_utility": scores.get(ACTION_B2, ""),
                "predicted_b3_utility": scores.get(ACTION_B3, ""),
                "true_b2_utility": sample.utility_by_action[ACTION_B2],
                "true_b3_utility": sample.utility_by_action[ACTION_B3],
                "threshold": "",
                "threshold_policy": "hard_topk",
                "constraint_satisfied": True,
                "constraint_fallback": False,
                "selected_latent_feature_count": len(selected_latent_features),
                "selected_latent_features_json": json.dumps(list(selected_latent_features)),
            }
        )
    return rows


def oracle_top_budget_rows(
    samples: Sequence[Sample],
    *,
    fraction: float,
    seed: int,
    budget: float,
    feature_group: str,
) -> List[Dict[str, Any]]:
    max_triggers = int(math.floor(float(budget) * len(samples) + 1e-12))
    ordered = sorted(samples, key=lambda sample: sample.oracle_utility, reverse=True)
    selected_names = {
        sample.image_name
        for sample in ordered[:max_triggers]
        if sample.oracle_action != ACTION_NONE and sample.oracle_utility > 0.0
    }
    rows: List[Dict[str, Any]] = []
    for sample in samples:
        selected = sample.oracle_action if sample.image_name in selected_names else ACTION_NONE
        rows.append(
            {
                "calibration_fraction": float(fraction),
                "seed": int(seed),
                "budget": float(budget),
                "feature_group": feature_group,
                "policy_id": "oracle_top_budget",
                "image_name": sample.image_name,
                "selected_action": selected,
                "oracle_action": sample.oracle_action,
                "selected_true_utility": sample.utility_by_action[selected],
                "oracle_utility": sample.oracle_utility,
                "regret": sample.oracle_utility - sample.utility_by_action[selected],
                "predicted_b2_utility": sample.utility_by_action[ACTION_B2],
                "predicted_b3_utility": sample.utility_by_action[ACTION_B3],
                "true_b2_utility": sample.utility_by_action[ACTION_B2],
                "true_b3_utility": sample.utility_by_action[ACTION_B3],
                "threshold": "",
                "threshold_policy": "oracle_top_budget",
                "constraint_satisfied": True,
                "constraint_fallback": False,
                "selected_latent_feature_count": 0,
                "selected_latent_features_json": "[]",
            }
        )
    return rows


def _summarize_detail(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    group_fields = ["calibration_fraction", "seed", "budget", "feature_group", "policy_id"]
    grouped: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    summary: List[Dict[str, Any]] = []
    for key, group_rows in sorted(grouped.items(), key=lambda item: tuple(str(v) for v in item[0])):
        total = len(group_rows)
        selected_counts = Counter(str(row["selected_action"]) for row in group_rows)
        oracle_counts = Counter(str(row["oracle_action"]) for row in group_rows)
        total_utility = sum(float(row["selected_true_utility"]) for row in group_rows)
        oracle_utility = sum(float(row["oracle_utility"]) for row in group_rows)
        trigger_count = total - selected_counts[ACTION_NONE]
        false_trigger_count = sum(
            1
            for row in group_rows
            if str(row["selected_action"]) != ACTION_NONE and float(row["selected_true_utility"]) <= 0.0
        )
        row_out = {field: key[idx] for idx, field in enumerate(group_fields)}
        row_out.update(
            {
                "n_samples": total,
                "mean_true_utility": total_utility / total if total else 0.0,
                "oracle_mean_utility": oracle_utility / total if total else 0.0,
                "oracle_capture_rate": total_utility / oracle_utility if oracle_utility > 1e-12 else 0.0,
                "mean_regret": (oracle_utility - total_utility) / total if total else 0.0,
                "action_accuracy": sum(
                    1 for row in group_rows if str(row["selected_action"]) == str(row["oracle_action"])
                )
                / total
                if total
                else 0.0,
                "predictor_trigger_rate": trigger_count / total if total else 0.0,
                "oracle_trigger_rate": (total - oracle_counts[ACTION_NONE]) / total if total else 0.0,
                "false_trigger_rate": false_trigger_count / total if total else 0.0,
                "false_trigger_per_trigger_rate": false_trigger_count / trigger_count if trigger_count else 0.0,
                "selected_b2_count": selected_counts[ACTION_B2],
                "selected_b3_count": selected_counts[ACTION_B3],
                "selected_none_count": selected_counts[ACTION_NONE],
                "oracle_b2_count": oracle_counts[ACTION_B2],
                "oracle_b3_count": oracle_counts[ACTION_B3],
                "oracle_none_count": oracle_counts[ACTION_NONE],
            }
        )
        summary.append(row_out)
    return summary


def _rank_summary(summary_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    group_fields = ["calibration_fraction", "budget", "feature_group", "policy_id"]
    grouped: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    out: List[Dict[str, Any]] = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(str(v) for v in item[0])):
        values: Dict[str, Any] = {field: key[idx] for idx, field in enumerate(group_fields)}
        for metric in (
            "mean_true_utility",
            "oracle_capture_rate",
            "predictor_trigger_rate",
            "false_trigger_rate",
            "false_trigger_per_trigger_rate",
            "action_accuracy",
        ):
            metric_values = [float(row[metric]) for row in rows]
            values[f"mean_{metric}"] = mean(metric_values) if metric_values else 0.0
            values[f"std_{metric}"] = pstdev(metric_values) if len(metric_values) > 1 else 0.0
        values["n_runs"] = len(rows)
        out.append(values)
    rank_groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in out:
        rank_groups[(row["calibration_fraction"], row["budget"])].append(row)
    for rows in rank_groups.values():
        rows.sort(key=lambda row: float(row["mean_mean_true_utility"]), reverse=True)
        for idx, row in enumerate(rows, start=1):
            row["rank_by_mean_utility"] = idx
    return sorted(
        out,
        key=lambda row: (
            float(row["calibration_fraction"]),
            float(row["budget"]),
            int(row.get("rank_by_mean_utility", 9999)),
            str(row["policy_id"]),
        ),
    )


def _action_confusion(detail_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    group_fields = ["calibration_fraction", "budget", "feature_group", "policy_id", "oracle_action", "selected_action"]
    counts: Dict[Tuple[Any, ...], int] = Counter(tuple(row[field] for field in group_fields) for row in detail_rows)
    totals: Dict[Tuple[Any, ...], int] = Counter(
        (row["calibration_fraction"], row["budget"], row["feature_group"], row["policy_id"], row["oracle_action"])
        for row in detail_rows
    )
    out: List[Dict[str, Any]] = []
    for key, count in sorted(counts.items(), key=lambda item: tuple(str(v) for v in item[0])):
        base = key[:5]
        out.append(
            {
                "calibration_fraction": key[0],
                "budget": key[1],
                "feature_group": key[2],
                "policy_id": key[3],
                "oracle_action": key[4],
                "selected_action": key[5],
                "count": count,
                "fraction_within_oracle_action": count / totals[base] if totals[base] else 0.0,
            }
        )
    return out


def _sample_rows(samples: Sequence[Sample]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sample in samples:
        non_latent = {key: value for key, value in sample.features.items() if not key.startswith("latent_")}
        rows.append(
            {
                "image_name": sample.image_name,
                "oracle_action": sample.oracle_action,
                "oracle_utility": sample.oracle_utility,
                "b2_true_utility": sample.utility_by_action[ACTION_B2],
                "b3_true_utility": sample.utility_by_action[ACTION_B3],
                "latent_feature_count": sum(1 for key in sample.features if key.startswith("latent_")),
                **sample.label_fields,
                **non_latent,
            }
        )
    return rows


def run_experiment(args: argparse.Namespace) -> None:
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    samples = build_samples(args)
    _write_csv(out / "samples.csv", _sample_rows(samples))

    detail_rows: List[Dict[str, Any]] = []
    coefficient_rows: List[Dict[str, Any]] = []
    for fraction in args.fractions:
        for seed in args.seeds:
            calibration_samples, test_samples = split_calibration_test(samples, fraction=float(fraction), seed=int(seed))
            for budget in args.budgets:
                for baseline in ("always_none", "always_b2_recall", "always_b3_tuned", "oracle_per_image"):
                    detail_rows.extend(
                        evaluate_policy_rows(
                            test_samples,
                            predictions=None,
                            threshold=0.0,
                            policy_id=baseline,
                            fraction=float(fraction),
                            seed=int(seed),
                            budget=float(budget),
                            feature_group="baseline",
                        )
                    )
                detail_rows.extend(
                    oracle_top_budget_rows(
                        test_samples,
                        fraction=float(fraction),
                        seed=int(seed),
                        budget=float(budget),
                        feature_group="oracle",
                    )
                )

            for feature_group in args.feature_groups:
                feature_names = feature_names_for_group(
                    samples,
                    feature_group,
                    latent_top_k=int(args.latent_top_k),
                    latent_selection_samples=calibration_samples,
                )
                selected_latent_features = tuple(name for name in feature_names if name.startswith("latent_"))
                if feature_group in {"H", "HC"} and not selected_latent_features:
                    raise RuntimeError(f"Feature group {feature_group} requires latent_* features, but none were loaded.")

                best_by_budget: Dict[float, Dict[str, Tuple[float, ThresholdSelection]]] = {}
                for budget in args.budgets:
                    best_for_policy: Dict[str, Tuple[float, ThresholdSelection]] = {}
                    for alpha in args.ridge_alpha_grid:
                        oof = _oof_predictions(
                            calibration_samples,
                            feature_names=feature_names,
                            alpha=float(alpha),
                            seed=int(seed) + int(round(float(budget) * 1000.0)),
                        )
                        selections = {
                            "budgeted": _select_threshold_details(
                                calibration_samples,
                                oof,
                                budget=float(budget),
                                max_false_trigger_rate=None,
                                threshold_policy="budget_only",
                            ),
                            "false_trigger_constrained": select_false_trigger_constrained_threshold(
                                calibration_samples,
                                oof,
                                budget=float(budget),
                                max_false_trigger_rate=float(args.max_false_trigger_rate),
                            ),
                        }
                        hard_score, hard_trigger, hard_false = _hard_topk_score(
                            calibration_samples,
                            oof,
                            budget=float(budget),
                        )
                        selections["hard_topk"] = ThresholdSelection(
                            threshold=0.0,
                            validation_mean_utility=hard_score,
                            validation_trigger_rate=hard_trigger,
                            validation_false_trigger_rate=hard_false,
                            threshold_policy="hard_topk",
                            constraint_satisfied=hard_trigger <= float(budget) + 1e-12,
                            constraint_fallback=False,
                        )
                        for suffix, selection in selections.items():
                            current = best_for_policy.get(suffix)
                            if current is None or (
                                selection.validation_mean_utility,
                                -selection.validation_false_trigger_rate,
                                -selection.validation_trigger_rate,
                            ) > (
                                current[1].validation_mean_utility,
                                -current[1].validation_false_trigger_rate,
                                -current[1].validation_trigger_rate,
                            ):
                                best_for_policy[suffix] = (float(alpha), selection)
                    best_by_budget[float(budget)] = best_for_policy

                for budget, policy_fits in best_by_budget.items():
                    for suffix, (alpha, selection) in policy_fits.items():
                        policy_id = f"ridge_{feature_group}_{suffix}"
                        model = train_ridge(calibration_samples, feature_names=feature_names, alpha=alpha)
                        predictions = {sample.image_name: predict_ridge(model, sample) for sample in test_samples}
                        for action, weights in model.weights_by_action.items():
                            for feature, weight in zip(list(model.feature_names) + ["intercept"], weights):
                                coefficient_rows.append(
                                    {
                                        "calibration_fraction": float(fraction),
                                        "seed": int(seed),
                                        "budget": float(budget),
                                        "feature_group": feature_group,
                                        "policy_id": policy_id,
                                        "threshold_policy": selection.threshold_policy,
                                        "action_id": action,
                                        "feature": feature,
                                        "weight": float(weight),
                                        "alpha_for_coefficients": alpha,
                                        "selected_latent_feature_count": len(selected_latent_features),
                                        "selected_latent_features_json": json.dumps(list(selected_latent_features)),
                                    }
                                )
                        for feature, weight in (
                            ("__selected_alpha__", alpha),
                            ("__selected_threshold__", selection.threshold),
                            ("__max_false_trigger_rate__", float(args.max_false_trigger_rate)),
                        ):
                            coefficient_rows.append(
                                {
                                    "calibration_fraction": float(fraction),
                                    "seed": int(seed),
                                    "budget": float(budget),
                                    "feature_group": feature_group,
                                    "policy_id": policy_id,
                                    "threshold_policy": selection.threshold_policy,
                                    "feature": feature,
                                    "weight": weight,
                                    "validation_mean_utility": selection.validation_mean_utility,
                                    "validation_trigger_rate": selection.validation_trigger_rate,
                                    "validation_false_trigger_rate": selection.validation_false_trigger_rate,
                                    "constraint_satisfied": selection.constraint_satisfied,
                                    "constraint_fallback": selection.constraint_fallback,
                                    "selected_latent_feature_count": len(selected_latent_features),
                                    "selected_latent_features_json": json.dumps(list(selected_latent_features)),
                                }
                            )
                        if suffix == "hard_topk":
                            detail_rows.extend(
                                hard_topk_policy_rows(
                                    test_samples,
                                    predictions=predictions,
                                    policy_id=policy_id,
                                    fraction=float(fraction),
                                    seed=int(seed),
                                    budget=float(budget),
                                    feature_group=feature_group,
                                    selected_latent_features=selected_latent_features,
                                )
                            )
                        else:
                            detail_rows.extend(
                                evaluate_policy_rows(
                                    test_samples,
                                    predictions=predictions,
                                    threshold=selection.threshold,
                                    policy_id=policy_id,
                                    fraction=float(fraction),
                                    seed=int(seed),
                                    budget=float(budget),
                                    feature_group=feature_group,
                                    threshold_policy=selection.threshold_policy,
                                    constraint_satisfied=selection.constraint_satisfied,
                                    constraint_fallback=selection.constraint_fallback,
                                    selected_latent_features=selected_latent_features,
                                )
                            )

    summary_rows = _summarize_detail(detail_rows)
    _write_csv(out / "prediction_detail.csv", detail_rows)
    _write_csv(out / "budget_summary.csv", summary_rows)
    _write_csv(out / "policy_rank_summary.csv", _rank_summary(summary_rows))
    _write_csv(out / "action_confusion.csv", _action_confusion(detail_rows))
    _write_csv(out / "model_coefficients.csv", coefficient_rows)
    config = {
        "backend_root": str(args.backend_root.expanduser().resolve()),
        "scenario": args.scenario,
        "gt_yolo_dir": str(args.gt_yolo_dir.expanduser().resolve()),
        "gt_split": args.gt_split,
        "gt_category_id": args.gt_category_id,
        "pred_class_ids": list(args.pred_class_ids),
        "latent_cache_csv": str(args.latent_cache_csv.expanduser().resolve()),
        "fractions": [float(value) for value in args.fractions],
        "seeds": [int(value) for value in args.seeds],
        "budgets": [float(value) for value in args.budgets],
        "feature_groups": list(args.feature_groups),
        "ridge_alpha_grid": [float(value) for value in args.ridge_alpha_grid],
        "max_false_trigger_rate": float(args.max_false_trigger_rate),
        "latent_top_k": int(args.latent_top_k),
        "max_images": int(args.max_images),
        "n_samples": len(samples),
        "utility": {
            "precision_penalty_weight": args.precision_penalty_weight,
            "lambda_latency": args.lambda_latency,
            "lambda_payload": args.lambda_payload,
            "min_utility": args.min_utility,
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"saved: {out}")
    print(f"samples: {len(samples)}")
    print(f"prediction_detail: {len(detail_rows)} rows")
    print(f"budget_summary: {len(summary_rows)} rows")


def main() -> None:
    run_experiment(_parse_args())


if __name__ == "__main__":
    main()
