#!/usr/bin/env python3
"""
Train and evaluate image-level communication gain predictors.

The existing communication selector uses scenario-level semantic gain records:
one average row per degradation/action. This script builds per-image labels from
backend_review_detail.csv and YOLO GT, then compares simple online policies:

- always none
- always B2_RECALL / B3_TUNED
- global mean utility lookup
- scenario-level mean utility lookup
- image-level ridge utility prediction, without degradation labels
- image-level ridge utility prediction, with degradation one-hot labels
- oracle per-image action

The image-level features are intentionally restricted to pre-collaboration
signals available from B0/B1 identity-view outputs. B2/B3 outcomes are used
only as supervised labels.
"""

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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.scale_aware_metrics import (  # noqa: E402
    LabeledBox,
    ScoredBox,
    bucket_for_box,
    compute_count_metrics,
)
from detection.degradation import apply_degradation  # noqa: E402

try:
    from jetson_split_executor import YoloSplitExecutorJetson  # noqa: E402
except ImportError:  # pragma: no cover - kept for older local layouts
    YoloSplitExecutorJetson = None  # type: ignore[assignment]


DEFAULT_BACKEND_ROOT = REPO_ROOT / "outputs" / "backend_review" / "20260419_visdrone_b3_tuned_formal_n100"
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "outputs" / "communication_selector" / "exp_20260429_008_image_level_gain_prediction"
)
DEFAULT_GT_YOLO_DIR = REPO_ROOT / "data" / "visdrone_det_yolo"
DEFAULT_LATENT_WEIGHTS = REPO_ROOT / "weights" / "best.pt"
DEFAULT_SCENARIOS = (
    "clean",
    "blur_heavy",
    "dark_heavy",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
)
COMMON_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ACTION_B2 = "B2_RECALL"
ACTION_B3 = "B3_TUNED"
ACTION_NONE = "none"
TARGET_ACTIONS = (ACTION_B2, ACTION_B3)
ACTION_CLASSES = (ACTION_NONE, ACTION_B2, ACTION_B3)


@dataclass(frozen=True)
class ImageGt:
    width: int
    height: int
    boxes: Tuple[LabeledBox, ...]


@dataclass(frozen=True)
class Sample:
    scenario: str
    image_name: str
    split: str
    features: Dict[str, float]
    utility_by_action: Dict[str, float]
    oracle_action: str
    oracle_utility: float
    label_fields: Dict[str, float]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run image-level communication gain prediction experiment.")
    parser.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND_ROOT)
    parser.add_argument("--scenario", nargs="*", default=list(DEFAULT_SCENARIOS))
    parser.add_argument(
        "--scenario-delta-csv",
        type=Path,
        default=None,
        help="Optional scenario-level delta CSV. Defaults to <backend-root>/_analysis/delta_vs_b0.csv.",
    )
    parser.add_argument("--gt-yolo-dir", type=Path, default=DEFAULT_GT_YOLO_DIR)
    parser.add_argument("--gt-split", type=str, default="val")
    parser.add_argument("--gt-category-id", type=int, default=3)
    parser.add_argument("--pred-class-id", type=int, default=3)
    parser.add_argument(
        "--pred-class-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional predicted class ids to merge into the target semantic.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.5)
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument(
        "--ridge-alpha-grid",
        type=float,
        nargs="*",
        default=[0.01, 0.1, 1.0, 10.0, 100.0],
        help="Validation grid for ridge alpha. If empty, --ridge-alpha is used.",
    )
    parser.add_argument(
        "--utility-threshold-grid",
        type=float,
        nargs="*",
        default=[0.0, 0.0025, 0.005, 0.01, 0.02, 0.04],
        help="Validation grid for calibrated trigger thresholds on predicted utility.",
    )
    parser.add_argument("--tree-max-depth", type=int, default=3)
    parser.add_argument("--tree-min-leaf", type=int, default=20)
    parser.add_argument("--tree-max-splits", type=int, default=16)
    parser.add_argument("--learned-state-epochs", type=int, default=500)
    parser.add_argument("--learned-state-lr", type=float, default=0.1)
    parser.add_argument("--learned-state-l2", type=float, default=0.01)
    parser.add_argument("--action-classifier-epochs", type=int, default=600)
    parser.add_argument("--action-classifier-lr", type=float, default=0.1)
    parser.add_argument("--action-classifier-l2", type=float, default=0.01)
    parser.add_argument("--action-classifier-weight-scale", type=float, default=100.0)
    parser.add_argument(
        "--action-confidence-threshold-grid",
        type=float,
        nargs="*",
        default=[0.0, 0.34, 0.4, 0.5, 0.6, 0.7, 0.8],
        help="Validation grid for direct action classifier confidence thresholds.",
    )
    parser.add_argument("--blur-guard-laplacian-log-max", type=float, default=5.0)
    parser.add_argument("--blur-guard-contrast-min", type=float, default=0.25)
    parser.add_argument("--blur-guard-haze-max", type=float, default=4.0)
    parser.add_argument("--blur-guard-utility-threshold", type=float, default=0.04)
    parser.add_argument(
        "--run-leave-one-scenario-out",
        action="store_true",
        help="Also evaluate generalization with each degradation scenario held out as test.",
    )
    parser.add_argument("--score-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.5)
    parser.add_argument("--small-area-ratio", type=float, default=0.01)
    parser.add_argument("--large-area-ratio", type=float, default=0.05)
    parser.add_argument(
        "--max-images-per-scenario",
        type=int,
        default=0,
        help="Limit image-level samples per degradation scenario. 0 means all images.",
    )
    parser.add_argument(
        "--enable-yolo-latent-features",
        action="store_true",
        help="Add YOLO intermediate-feature statistics to image-level samples.",
    )
    parser.add_argument("--latent-weights", type=Path, default=DEFAULT_LATENT_WEIGHTS)
    parser.add_argument("--latent-device", type=str, default="cpu")
    parser.add_argument("--latent-layers", type=int, nargs="*", default=[15, 18, 21])
    parser.add_argument("--latent-cache-csv", type=Path, default=None)
    parser.add_argument(
        "--latent-ridge-alpha-grid",
        type=float,
        nargs="*",
        default=[0.1, 1.0, 10.0, 100.0, 1000.0],
        help="Validation grid for YOLO-latent ridge policies.",
    )
    parser.add_argument(
        "--transfer-target-backend-root",
        type=Path,
        default=None,
        help=(
            "Enable source->target transfer evaluation. The normal backend/GT "
            "arguments define the source dataset; these transfer-target "
            "arguments define the target dataset used only for evaluation."
        ),
    )
    parser.add_argument("--transfer-target-scenario", nargs="*", default=["clean"])
    parser.add_argument(
        "--transfer-target-gt-yolo-dir",
        type=Path,
        default=REPO_ROOT / "data" / "dronevehicle_yolo",
    )
    parser.add_argument("--transfer-target-gt-split", type=str, default="val")
    parser.add_argument("--transfer-target-gt-category-id", type=int, default=0)
    parser.add_argument("--transfer-target-pred-class-id", type=int, default=3)
    parser.add_argument(
        "--transfer-target-pred-class-ids",
        type=int,
        nargs="+",
        default=[3, 4, 5, 8],
        help="Predicted class ids to merge for target transfer evaluation.",
    )
    parser.add_argument(
        "--transfer-target-calibration-fraction",
        type=float,
        default=0.0,
        help=(
            "Optional fraction of target image names used as validation/calibration "
            "samples while model weights remain trained on the source dataset."
        ),
    )
    parser.add_argument(
        "--transfer-target-latent-cache-csv",
        type=Path,
        default=None,
        help="Optional target YOLO latent feature cache for transfer mode.",
    )
    return parser.parse_args()


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: set[str] = set()
        inferred: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    inferred.append(key)
        fieldnames = inferred
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
    image_name_by_stem: Dict[str, str] = {}
    for image_name in image_paths:
        stem = Path(image_name).stem
        if stem in image_name_by_stem:
            raise RuntimeError(f"Duplicate image stem in {image_dir}: {stem}")
        image_name_by_stem[stem] = image_name

    sizes = {image_name: _read_image_size(path) for image_name, path in image_paths.items()}
    boxes_by_name: Dict[str, List[LabeledBox]] = {name: [] for name in image_paths}
    for label_path in sorted(label_dir.glob("*.txt")):
        image_name = image_name_by_stem.get(label_path.stem)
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
        image_name: ImageGt(width=width, height=height, boxes=tuple(boxes_by_name[image_name]))
        for image_name, (width, height) in sizes.items()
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


def _resolve_pred_class_ids(args: argparse.Namespace) -> set[int]:
    values = args.pred_class_ids if args.pred_class_ids is not None else [args.pred_class_id]
    return {int(value) for value in values}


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
        return {
            "mean": 0.0,
            "max": 0.0,
            "min": 0.0,
            "std": 0.0,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "std": float(arr.std()),
    }


def _box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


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
    out = {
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
        f"{prefix}_small_pred_fraction": float(small_count) / float(len(preds)) if preds else 0.0,
    }
    return out


def _image_quality_features(
    *,
    image_path: Path,
    scenario: str,
    img_w: int,
    img_h: int,
) -> Dict[str, float]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image for quality features: {image_path}")
    resized = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_LINEAR)
    degraded = apply_degradation(resized, scenario=scenario, view_id="uav_identity")
    gray = cv2.cvtColor(degraded, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(degraded, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    degraded_f = degraded.astype(np.float32) / 255.0
    dark_channel = np.min(degraded_f, axis=2)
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


def _latent_cache_path(args: argparse.Namespace) -> Path:
    if args.latent_cache_csv is not None:
        return args.latent_cache_csv.expanduser().resolve()
    return args.output_dir.expanduser().resolve() / "yolo_latent_features.csv"


def _load_latent_cache(path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    if not path.is_file():
        return {}
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in _read_csv(path):
        scenario = str(row.get("scenario", ""))
        image_name = str(row.get("image_name", ""))
        if not scenario or not image_name:
            continue
        features = {
            key: _safe_float(value)
            for key, value in row.items()
            if key.startswith("latent_")
        }
        out[(scenario, image_name)] = features
    return out


def _write_latent_cache(path: Path, cache: Mapping[Tuple[str, str], Mapping[str, float]]) -> None:
    rows: List[Dict[str, Any]] = []
    for scenario, image_name in sorted(cache):
        rows.append(
            {
                "scenario": scenario,
                "image_name": image_name,
                **dict(cache[(scenario, image_name)]),
            }
        )
    _write_csv(path, _stringify(rows))


def _cache_has_latent_layers(features: Mapping[str, float], layers: Sequence[int]) -> bool:
    return all(
        any(key.startswith(f"latent_l{int(layer)}_") for key in features)
        for layer in layers
    )


def _latent_features_from_tensor(layer_id: int, value: Any) -> Dict[str, float]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is present in the project env
        raise RuntimeError("YOLO latent features require torch.") from exc

    if not torch.is_tensor(value):
        return {}
    tensor = value.detach().to(dtype=torch.float32)
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        return {}
    channels = int(tensor.shape[0])
    flat = tensor.reshape(channels, -1)
    channel_mean = flat.mean(dim=1).cpu().numpy()
    channel_std = flat.std(dim=1, unbiased=False).cpu().numpy()
    abs_tensor = tensor.abs()
    prefix = f"latent_l{int(layer_id)}"
    out: Dict[str, float] = {
        f"{prefix}_global_mean": float(tensor.mean().item()),
        f"{prefix}_global_std": float(tensor.std(unbiased=False).item()),
        f"{prefix}_global_abs_mean": float(abs_tensor.mean().item()),
        f"{prefix}_global_max": float(tensor.max().item()),
        f"{prefix}_global_abs_max": float(abs_tensor.max().item()),
        f"{prefix}_sparsity_abs_lt_1e_3": float((abs_tensor < 1e-3).to(dtype=torch.float32).mean().item()),
    }
    for idx, value_mean in enumerate(channel_mean):
        out[f"{prefix}_c{idx:03d}_mean"] = float(value_mean)
    for idx, value_std in enumerate(channel_std):
        out[f"{prefix}_c{idx:03d}_std"] = float(value_std)
    return out


class YoloLatentFeatureExtractor:
    def __init__(
        self,
        *,
        weights: Path,
        device: str,
        layers: Sequence[int],
    ) -> None:
        if YoloSplitExecutorJetson is None:
            raise RuntimeError("YoloSplitExecutorJetson is unavailable; cannot extract YOLO latent features.")
        if not layers:
            raise ValueError("--latent-layers must contain at least one layer id.")
        self.layers = tuple(sorted({int(layer) for layer in layers}))
        self.executor = YoloSplitExecutorJetson(model_path=weights, device=device)
        n_layers = len(self.executor.net.model)
        for layer in self.layers:
            if layer < 0 or layer >= n_layers:
                raise ValueError(f"Invalid latent layer {layer}; model has {n_layers} layers.")

    def extract(
        self,
        *,
        image_path: Path,
        scenario: str,
        img_w: int,
        img_h: int,
    ) -> Dict[str, float]:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch is present in the project env
            raise RuntimeError("YOLO latent features require torch.") from exc

        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image for YOLO latent features: {image_path}")
        resized = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_LINEAR)
        degraded = apply_degradation(resized, scenario=scenario, view_id="uav_identity")
        rgb = cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(dtype=torch.float32) / 255.0
        tensor = tensor.unsqueeze(0).to(self.executor.device, non_blocking=True)

        outputs: Dict[int, Any] = {}
        max_layer = max(self.layers)
        with torch.no_grad():
            x = tensor
            for idx, module in enumerate(self.executor.net.model):
                if idx == 0:
                    x_in = x
                else:
                    x_in = self.executor._build_module_input(idx, outputs)
                outputs[idx] = module(x_in)
                if idx >= max_layer:
                    break

        features: Dict[str, float] = {}
        for layer in self.layers:
            features.update(_latent_features_from_tensor(layer, outputs[layer]))
        return features


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)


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
        "tp": float(overall.tp),
        "fp": float(overall.fp),
        "fn": float(overall.fn),
        "tp_small": float(small.tp),
        "fn_small": float(small.fn),
        "latency_ms": _safe_float(row.get("e2e_total_ms")),
        "payload_bytes": _safe_float(row.get("transmission_payload_bytes")),
    }


def _load_action_rows(backend_root: Path, scenario: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    path = backend_root / scenario / "backend_review_detail.csv"
    if not path.is_file():
        flat_path = backend_root / "backend_review_detail.csv"
        if flat_path.is_file():
            path = flat_path
        else:
            raise FileNotFoundError(f"Missing backend detail CSV: {path}")
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    action_aliases = {
        "B2": ACTION_B2,
        ACTION_B2: ACTION_B2,
        "B3": ACTION_B3,
        ACTION_B3: ACTION_B3,
    }
    for row in _read_csv(path):
        action_id = str(row.get("action_id", ""))
        canonical_action_id = action_aliases.get(action_id, action_id)
        if canonical_action_id not in {"B0", "B1", ACTION_B2, ACTION_B3}:
            continue
        row = dict(row)
        row["action_id"] = canonical_action_id
        key = (Path(str(row.get("image_name", ""))).name, canonical_action_id)
        out[key] = row
    return out


def _oracle_action(utility_b2: float, utility_b3: float, *, min_utility: float) -> Tuple[str, float]:
    candidates = {
        ACTION_NONE: 0.0,
        ACTION_B2: utility_b2,
        ACTION_B3: utility_b3,
    }
    action, utility = max(
        candidates.items(),
        key=lambda item: (item[1], item[0] == ACTION_NONE, item[0]),
    )
    if utility <= min_utility:
        return ACTION_NONE, 0.0
    return action, utility


def _build_samples(args: argparse.Namespace) -> List[Sample]:
    gt_by_name = _load_gt_from_yolo(args.gt_yolo_dir, split=args.gt_split, category_id=args.gt_category_id)
    image_dir = args.gt_yolo_dir.expanduser().resolve() / "images" / args.gt_split
    pred_class_ids = _resolve_pred_class_ids(args)
    latent_cache_path = _latent_cache_path(args)
    latent_cache: Dict[Tuple[str, str], Dict[str, float]] = (
        _load_latent_cache(latent_cache_path) if args.enable_yolo_latent_features else {}
    )
    latent_cache_changed = False
    latent_extractor: YoloLatentFeatureExtractor | None = None
    samples: List[Sample] = []
    for scenario in args.scenario:
        rows = _load_action_rows(args.backend_root.expanduser().resolve(), scenario)
        image_names = sorted({image_name for image_name, action_id in rows if action_id == "B0"})
        if int(args.max_images_per_scenario) > 0:
            image_names = image_names[: int(args.max_images_per_scenario)]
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

            b0 = _metric_fields_for_action(
                row=b0_row,
                gt=gt,
                pred_class_ids=pred_class_ids,
                iou_thres=args.iou_thres,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
                large_area_ratio=args.large_area_ratio,
            )
            b2 = _metric_fields_for_action(
                row=b2_row,
                gt=gt,
                pred_class_ids=pred_class_ids,
                iou_thres=args.iou_thres,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
                large_area_ratio=args.large_area_ratio,
            )
            b3 = _metric_fields_for_action(
                row=b3_row,
                gt=gt,
                pred_class_ids=pred_class_ids,
                iou_thres=args.iou_thres,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
                large_area_ratio=args.large_area_ratio,
            )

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
            quality_b3 = delta_b3_f1
            utility_b3 = (
                quality_b3
                - args.precision_penalty_weight * max(0.0, -delta_b3_precision)
                - args.lambda_latency * (b3["latency_ms"] - b0["latency_ms"])
                - args.lambda_payload * (b3["payload_bytes"] - b0["payload_bytes"])
            )

            features = {}
            features.update(_detection_features(
                prefix="b0",
                row=b0_row,
                pred_class_ids=pred_class_ids,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
            ))
            features.update(_detection_features(
                prefix="b1",
                row=b1_row,
                pred_class_ids=pred_class_ids,
                score_thres=args.score_thres,
                small_area_ratio=args.small_area_ratio,
            ))
            features["proposal_extra_count"] = features["b1_num_det"] - features["b0_num_det"]
            features["proposal_count_ratio"] = features["b1_num_det"] / max(features["b0_num_det"], 1.0)
            features["proposal_payload_extra"] = features["b1_payload_bytes"] - features["b0_payload_bytes"]
            features["proposal_latency_extra"] = features["b1_latency_ms"] - features["b0_latency_ms"]
            features["proposal_low_conf_extra"] = features["b1_low_conf_count"] - features["b0_low_conf_count"]
            features["proposal_score_mean_delta"] = features["b1_score_mean"] - features["b0_score_mean"]
            features["proposal_small_fraction_delta"] = (
                features["b1_small_pred_fraction"] - features["b0_small_pred_fraction"]
            )
            features.update(
                _image_quality_features(
                    image_path=image_dir / image_name,
                    scenario=scenario,
                    img_w=max(_safe_int(b0_row.get("img_w"), gt.width), 1),
                    img_h=max(_safe_int(b0_row.get("img_h"), gt.height), 1),
                )
            )
            if args.enable_yolo_latent_features:
                cache_key = (scenario, image_name)
                cached_features = latent_cache.get(cache_key, {})
                if not _cache_has_latent_layers(cached_features, args.latent_layers):
                    if latent_extractor is None:
                        latent_extractor = YoloLatentFeatureExtractor(
                            weights=args.latent_weights.expanduser().resolve(),
                            device=args.latent_device,
                            layers=args.latent_layers,
                        )
                    cached_features = latent_extractor.extract(
                        image_path=image_dir / image_name,
                        scenario=scenario,
                        img_w=max(_safe_int(b0_row.get("img_w"), gt.width), 1),
                        img_h=max(_safe_int(b0_row.get("img_h"), gt.height), 1),
                    )
                    latent_cache[cache_key] = cached_features
                    latent_cache_changed = True
                features.update(cached_features)

            oracle_action, oracle_utility = _oracle_action(
                utility_b2,
                utility_b3,
                min_utility=args.min_utility,
            )
            label_fields = {
                "b0_precision": b0["precision"],
                "b0_recall": b0["recall"],
                "b0_f1": b0["f1"],
                "b0_small_recall": b0["small_recall"],
                "b0_n_gt": b0["n_gt"],
                "b0_n_gt_small": b0["n_gt_small"],
                "b2_delta_precision": delta_b2_precision,
                "b2_delta_recall": delta_b2_recall,
                "b2_delta_small_recall": delta_b2_small_recall,
                "b2_delta_f1": delta_b2_f1,
                "b2_quality_target": quality_b2,
                "b2_extra_latency_ms": b2["latency_ms"] - b0["latency_ms"],
                "b2_extra_payload_bytes": b2["payload_bytes"] - b0["payload_bytes"],
                "b2_true_utility": utility_b2,
                "b3_delta_precision": delta_b3_precision,
                "b3_delta_recall": delta_b3_recall,
                "b3_delta_small_recall": delta_b3_small_recall,
                "b3_delta_f1": delta_b3_f1,
                "b3_quality_target": quality_b3,
                "b3_extra_latency_ms": b3["latency_ms"] - b0["latency_ms"],
                "b3_extra_payload_bytes": b3["payload_bytes"] - b0["payload_bytes"],
                "b3_true_utility": utility_b3,
            }
            samples.append(
                Sample(
                    scenario=scenario,
                    image_name=image_name,
                    split="",
                    features=features,
                    utility_by_action={
                        ACTION_NONE: 0.0,
                        ACTION_B2: utility_b2,
                        ACTION_B3: utility_b3,
                    },
                    oracle_action=oracle_action,
                    oracle_utility=oracle_utility,
                    label_fields=label_fields,
                )
            )
    if args.enable_yolo_latent_features and latent_cache_changed:
        _write_latent_cache(latent_cache_path, latent_cache)
    return samples


def _assign_splits(
    samples: Sequence[Sample],
    *,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> List[Sample]:
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if validation_fraction < 0.0 or validation_fraction >= 1.0:
        raise ValueError("--validation-fraction must be in [0, 1).")
    if test_fraction + validation_fraction >= 1.0:
        raise ValueError("--test-fraction + --validation-fraction must be less than 1.")
    image_names = sorted({sample.image_name for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(image_names)
    test_count = max(1, int(round(len(image_names) * test_fraction)))
    validation_count = int(round(len(image_names) * validation_fraction))
    test_images = set(image_names[:test_count])
    validation_images = set(image_names[test_count : test_count + validation_count])
    out: List[Sample] = []
    for sample in samples:
        if sample.image_name in test_images:
            split = "test"
        elif sample.image_name in validation_images:
            split = "validation"
        else:
            split = "train"
        out.append(
            Sample(
                scenario=sample.scenario,
                image_name=sample.image_name,
                split=split,
                features=sample.features,
                utility_by_action=sample.utility_by_action,
                oracle_action=sample.oracle_action,
                oracle_utility=sample.oracle_utility,
                label_fields=sample.label_fields,
            )
        )
    return out


def _replace_sample_split(sample: Sample, split: str) -> Sample:
    return Sample(
        scenario=sample.scenario,
        image_name=sample.image_name,
        split=split,
        features=sample.features,
        utility_by_action=sample.utility_by_action,
        oracle_action=sample.oracle_action,
        oracle_utility=sample.oracle_utility,
        label_fields=sample.label_fields,
    )


def _assign_train_validation(
    samples: Sequence[Sample],
    *,
    validation_fraction: float,
    seed: int,
) -> List[Sample]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1 for transfer source splitting.")
    image_names = sorted({sample.image_name for sample in samples})
    if len(image_names) < 2:
        raise RuntimeError("Transfer source split requires at least two image names.")
    rng = random.Random(seed)
    rng.shuffle(image_names)
    validation_count = max(1, int(round(len(image_names) * validation_fraction)))
    validation_count = min(validation_count, len(image_names) - 1)
    validation_images = set(image_names[:validation_count])
    return [
        _replace_sample_split(sample, "validation" if sample.image_name in validation_images else "train")
        for sample in samples
    ]


def _assign_transfer_target_splits(
    samples: Sequence[Sample],
    *,
    calibration_fraction: float,
    seed: int,
) -> List[Sample]:
    if calibration_fraction <= 0.0:
        return [_replace_sample_split(sample, "test") for sample in samples]
    if calibration_fraction >= 1.0:
        raise ValueError("--transfer-target-calibration-fraction must be less than 1.0.")
    image_names = sorted({sample.image_name for sample in samples})
    if len(image_names) < 2:
        raise RuntimeError("Transfer target calibration split requires at least two image names.")
    rng = random.Random(seed)
    rng.shuffle(image_names)
    calibration_count = max(1, int(round(len(image_names) * calibration_fraction)))
    calibration_count = min(calibration_count, len(image_names) - 1)
    calibration_images = set(image_names[:calibration_count])
    return [
        _replace_sample_split(sample, "validation" if sample.image_name in calibration_images else "test")
        for sample in samples
    ]


def _base_feature_names(samples: Sequence[Sample]) -> List[str]:
    keys = sorted({key for sample in samples for key in sample.features})
    return keys


def _scenario_names(samples: Sequence[Sample]) -> List[str]:
    return sorted({sample.scenario for sample in samples})


def _feature_vector(
    sample: Sample,
    *,
    feature_names: Sequence[str],
    scenario_names: Sequence[str] = (),
) -> List[float]:
    values = [float(sample.features.get(name, 0.0)) for name in feature_names]
    values.extend(1.0 if sample.scenario == scenario else 0.0 for scenario in scenario_names)
    return values


@dataclass(frozen=True)
class RidgeModel:
    feature_names: Tuple[str, ...]
    scenario_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    weights_by_action: Dict[str, np.ndarray]


def _train_ridge(
    train_samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
    scenario_names: Sequence[str],
    alpha: float,
) -> RidgeModel:
    if not train_samples:
        raise RuntimeError("No train samples.")
    x = np.asarray(
        [
            _feature_vector(sample, feature_names=feature_names, scenario_names=scenario_names)
            for sample in train_samples
        ],
        dtype=float,
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    x_norm = (x - mean) / std
    design = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1))], axis=1)
    reg = np.eye(design.shape[1], dtype=float) * float(alpha)
    reg[-1, -1] = 0.0
    weights_by_action: Dict[str, np.ndarray] = {}
    xtx = design.T @ design
    for action in TARGET_ACTIONS:
        y = np.asarray([sample.utility_by_action[action] for sample in train_samples], dtype=float)
        weights_by_action[action] = np.linalg.solve(xtx + reg, design.T @ y)
    return RidgeModel(
        feature_names=tuple(feature_names),
        scenario_names=tuple(scenario_names),
        mean=mean,
        std=std,
        weights_by_action=weights_by_action,
    )


def _predict_ridge(model: RidgeModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray(
        _feature_vector(sample, feature_names=model.feature_names, scenario_names=model.scenario_names),
        dtype=float,
    )
    x_norm = (x - model.mean) / model.std
    design = np.concatenate([x_norm, np.asarray([1.0])])
    return {
        action: float(design @ weights)
        for action, weights in model.weights_by_action.items()
    }


@dataclass(frozen=True)
class ScenarioCentroidModel:
    feature_names: Tuple[str, ...]
    scenario_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    centroids: Dict[str, np.ndarray]


def _visual_state_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted({key for sample in samples for key in sample.features if key.startswith("img_")})


def _latent_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted({key for sample in samples for key in sample.features if key.startswith("latent_")})


def _exclude_latent_feature_names(feature_names: Sequence[str]) -> List[str]:
    return [name for name in feature_names if not name.startswith("latent_")]


def _visual_augmented_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted(
        {
            key
            for sample in samples
            for key in sample.features
            if not key.startswith("latent_")
        }
    )


def _latent_state_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted(
        {
            key
            for sample in samples
            for key in sample.features
            if key.startswith("latent_") or key.startswith("learned_scenario_")
        }
    )


def _hybrid_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted(
        {
            key
            for sample in samples
            for key in sample.features
            if key.startswith("latent_") or not key.startswith("learned_scenario_")
        }
    )


def _hybrid_state_feature_names(samples: Sequence[Sample]) -> List[str]:
    return sorted(
        {
            key
            for sample in samples
            for key in sample.features
            if key.startswith("latent_") or key.startswith("learned_scenario_") or not key.startswith("est_scenario_")
        }
    )


def _train_scenario_centroid(
    train_samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
) -> ScenarioCentroidModel:
    if not train_samples:
        raise RuntimeError("No train samples for scenario-state estimator.")
    if not feature_names:
        raise RuntimeError("No visual-state features for scenario-state estimator.")
    x = np.asarray(
        [[float(sample.features.get(name, 0.0)) for name in feature_names] for sample in train_samples],
        dtype=float,
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    x_norm = (x - mean) / std
    scenario_names = tuple(sorted({sample.scenario for sample in train_samples}))
    centroids: Dict[str, np.ndarray] = {}
    for scenario in scenario_names:
        idx = [i for i, sample in enumerate(train_samples) if sample.scenario == scenario]
        centroids[scenario] = x_norm[idx, :].mean(axis=0)
    return ScenarioCentroidModel(
        feature_names=tuple(feature_names),
        scenario_names=scenario_names,
        mean=mean,
        std=std,
        centroids=centroids,
    )


def _estimated_state_features(model: ScenarioCentroidModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray([float(sample.features.get(name, 0.0)) for name in model.feature_names], dtype=float)
    x_norm = (x - model.mean) / model.std
    distances = np.asarray(
        [float(np.mean((x_norm - model.centroids[scenario]) ** 2)) for scenario in model.scenario_names],
        dtype=float,
    )
    if len(distances) == 0:
        return {
            "est_scenario_confidence": 0.0,
            "est_scenario_entropy": 0.0,
            "est_scenario_distance_min": 0.0,
        }
    scores = -distances
    scores = scores - float(scores.max())
    exp_scores = np.exp(scores)
    probs = exp_scores / max(float(exp_scores.sum()), 1e-12)
    max_prob = float(probs.max())
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    norm_entropy = entropy / math.log(float(len(probs))) if len(probs) > 1 else 0.0
    out = {
        f"est_scenario_prob={scenario}": float(prob)
        for scenario, prob in zip(model.scenario_names, probs)
    }
    out.update(
        {
            "est_scenario_confidence": max_prob,
            "est_scenario_entropy": norm_entropy,
            "est_scenario_distance_min": float(distances.min()),
        }
    )
    return out


def _with_estimated_state(sample: Sample, model: ScenarioCentroidModel) -> Sample:
    features = dict(sample.features)
    features.update(_estimated_state_features(model, sample))
    return Sample(
        scenario=sample.scenario,
        image_name=sample.image_name,
        split=sample.split,
        features=features,
        utility_by_action=sample.utility_by_action,
        oracle_action=sample.oracle_action,
        oracle_utility=sample.oracle_utility,
        label_fields=sample.label_fields,
    )


@dataclass(frozen=True)
class LearnedStateModel:
    feature_names: Tuple[str, ...]
    scenario_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-12)


def _train_learned_state(
    train_samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
    epochs: int,
    lr: float,
    l2: float,
) -> LearnedStateModel:
    if not train_samples:
        raise RuntimeError("No train samples for learned state estimator.")
    if not feature_names:
        raise RuntimeError("No visual-state features for learned state estimator.")
    scenario_names = tuple(sorted({sample.scenario for sample in train_samples}))
    scenario_to_idx = {scenario: idx for idx, scenario in enumerate(scenario_names)}
    x = np.asarray(
        [[float(sample.features.get(name, 0.0)) for name in feature_names] for sample in train_samples],
        dtype=float,
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    x_norm = (x - mean) / std
    design = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=float)], axis=1)
    y = np.asarray([scenario_to_idx[sample.scenario] for sample in train_samples], dtype=int)
    one_hot = np.zeros((len(train_samples), len(scenario_names)), dtype=float)
    one_hot[np.arange(len(train_samples)), y] = 1.0
    weights = np.zeros((design.shape[1], len(scenario_names)), dtype=float)
    step = float(lr)
    for epoch in range(max(1, int(epochs))):
        probs = _softmax(design @ weights)
        grad = design.T @ (probs - one_hot) / float(len(train_samples))
        grad[:-1, :] += float(l2) * weights[:-1, :]
        weights -= step * grad
        if epoch and epoch % 200 == 0:
            step *= 0.7
    return LearnedStateModel(
        feature_names=tuple(feature_names),
        scenario_names=scenario_names,
        mean=mean,
        std=std,
        weights=weights,
    )


def _learned_state_features(model: LearnedStateModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray([float(sample.features.get(name, 0.0)) for name in model.feature_names], dtype=float)
    x_norm = (x - model.mean) / model.std
    design = np.concatenate([x_norm, np.asarray([1.0])])[None, :]
    probs = _softmax(design @ model.weights)[0]
    max_prob = float(probs.max()) if len(probs) else 0.0
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12)))) if len(probs) else 0.0
    norm_entropy = entropy / math.log(float(len(probs))) if len(probs) > 1 else 0.0
    out = {
        f"learned_scenario_prob={scenario}": float(prob)
        for scenario, prob in zip(model.scenario_names, probs)
    }
    out.update(
        {
            "learned_scenario_confidence": max_prob,
            "learned_scenario_entropy": norm_entropy,
        }
    )
    if "blur_heavy" in model.scenario_names:
        blur_idx = model.scenario_names.index("blur_heavy")
        out["learned_scenario_prob=blur_heavy"] = float(probs[blur_idx])
    else:
        out["learned_scenario_prob=blur_heavy"] = 0.0
    return out


def _with_learned_state(sample: Sample, model: LearnedStateModel) -> Sample:
    features = dict(sample.features)
    features.update(_learned_state_features(model, sample))
    return Sample(
        scenario=sample.scenario,
        image_name=sample.image_name,
        split=sample.split,
        features=features,
        utility_by_action=sample.utility_by_action,
        oracle_action=sample.oracle_action,
        oracle_utility=sample.oracle_utility,
        label_fields=sample.label_fields,
    )


@dataclass(frozen=True)
class ActionClassifierModel:
    feature_names: Tuple[str, ...]
    scenario_names: Tuple[str, ...]
    action_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray


def _oracle_margin(sample: Sample) -> float:
    values = sorted(
        [float(sample.utility_by_action.get(action, 0.0)) for action in ACTION_CLASSES],
        reverse=True,
    )
    if len(values) < 2:
        return max(0.0, values[0]) if values else 0.0
    return max(0.0, values[0] - values[1])


def _action_sample_weight(sample: Sample, *, mode: str, scale: float) -> float:
    if mode == "uniform":
        signal = 0.0
    elif mode == "oracle_utility":
        signal = max(0.0, float(sample.oracle_utility))
    elif mode == "regret_margin":
        signal = _oracle_margin(sample)
    else:
        raise ValueError(f"Unknown action classifier sample-weight mode: {mode}")
    return 1.0 + float(scale) * signal


def _train_action_classifier(
    train_samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
    scenario_names: Sequence[str],
    weight_mode: str,
    weight_scale: float,
    epochs: int,
    lr: float,
    l2: float,
) -> ActionClassifierModel:
    if not train_samples:
        raise RuntimeError("No train samples for direct action classifier.")
    x = np.asarray(
        [
            _feature_vector(sample, feature_names=feature_names, scenario_names=scenario_names)
            for sample in train_samples
        ],
        dtype=float,
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    x_norm = (x - mean) / std
    design = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=float)], axis=1)
    action_to_idx = {action: idx for idx, action in enumerate(ACTION_CLASSES)}
    y = np.asarray([action_to_idx[sample.oracle_action] for sample in train_samples], dtype=int)
    one_hot = np.zeros((len(train_samples), len(ACTION_CLASSES)), dtype=float)
    one_hot[np.arange(len(train_samples)), y] = 1.0
    sample_weights = np.asarray(
        [
            _action_sample_weight(sample, mode=weight_mode, scale=weight_scale)
            for sample in train_samples
        ],
        dtype=float,
    )
    sample_weights = np.maximum(sample_weights, 1e-6)
    weights = np.zeros((design.shape[1], len(ACTION_CLASSES)), dtype=float)
    step = float(lr)
    normalizer = max(float(sample_weights.sum()), 1e-12)
    for epoch in range(max(1, int(epochs))):
        probs = _softmax(design @ weights)
        residual = (probs - one_hot) * sample_weights[:, None]
        grad = design.T @ residual / normalizer
        grad[:-1, :] += float(l2) * weights[:-1, :]
        weights -= step * grad
        if epoch and epoch % 200 == 0:
            step *= 0.7
    return ActionClassifierModel(
        feature_names=tuple(feature_names),
        scenario_names=tuple(scenario_names),
        action_names=ACTION_CLASSES,
        mean=mean,
        std=std,
        weights=weights,
    )


def _predict_action_classifier(model: ActionClassifierModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray(
        _feature_vector(sample, feature_names=model.feature_names, scenario_names=model.scenario_names),
        dtype=float,
    )
    x_norm = (x - model.mean) / model.std
    design = np.concatenate([x_norm, np.asarray([1.0])])[None, :]
    probs = _softmax(design @ model.weights)[0]
    return {
        action: float(prob)
        for action, prob in zip(model.action_names, probs)
    }


def _is_blur_like(sample: Sample, *, laplacian_log_max: float, contrast_min: float, haze_max: float) -> bool:
    return (
        float(sample.features.get("img_laplacian_log", 0.0)) <= laplacian_log_max
        and float(sample.features.get("img_contrast_p95_p05", 0.0)) >= contrast_min
        and float(sample.features.get("img_haze_proxy", 0.0)) <= haze_max
    )


def _select_with_blur_guard(
    scores: Mapping[str, float],
    sample: Sample,
    *,
    min_utility: float,
    guard_utility_threshold: float,
    laplacian_log_max: float,
    contrast_min: float,
    haze_max: float,
) -> str:
    threshold = guard_utility_threshold if _is_blur_like(
        sample,
        laplacian_log_max=laplacian_log_max,
        contrast_min=contrast_min,
        haze_max=haze_max,
    ) else min_utility
    return _select_from_scores(scores, min_utility=threshold)


@dataclass(frozen=True)
class RegressionTreeNode:
    value: float
    feature_index: int = -1
    threshold: float = 0.0
    left: "RegressionTreeNode | None" = None
    right: "RegressionTreeNode | None" = None


@dataclass(frozen=True)
class TreeModel:
    feature_names: Tuple[str, ...]
    roots_by_action: Dict[str, RegressionTreeNode]


def _tree_sse(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    centered = values - float(values.mean())
    return float(centered @ centered)


def _candidate_thresholds(values: np.ndarray, *, max_splits: int) -> np.ndarray:
    unique_values = np.unique(values)
    if unique_values.size <= 1:
        return np.asarray([], dtype=float)
    if unique_values.size <= max_splits:
        return (unique_values[:-1] + unique_values[1:]) / 2.0
    quantiles = np.linspace(0.05, 0.95, max_splits)
    return np.unique(np.quantile(values, quantiles))


def _build_regression_tree(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int,
    min_leaf: int,
    max_splits: int,
) -> RegressionTreeNode:
    value = float(y.mean()) if y.size else 0.0
    if max_depth <= 0 or y.size < max(2, min_leaf * 2) or _tree_sse(y) <= 1e-12:
        return RegressionTreeNode(value=value)

    base_sse = _tree_sse(y)
    best_feature = -1
    best_threshold = 0.0
    best_sse = base_sse
    best_mask: np.ndarray | None = None
    for feature_idx in range(x.shape[1]):
        values = x[:, feature_idx]
        for threshold in _candidate_thresholds(values, max_splits=max_splits):
            mask = values <= threshold
            left_count = int(mask.sum())
            right_count = int((~mask).sum())
            if left_count < min_leaf or right_count < min_leaf:
                continue
            split_sse = _tree_sse(y[mask]) + _tree_sse(y[~mask])
            if split_sse < best_sse:
                best_feature = feature_idx
                best_threshold = float(threshold)
                best_sse = split_sse
                best_mask = mask

    if best_feature < 0 or best_mask is None or best_sse >= base_sse - 1e-12:
        return RegressionTreeNode(value=value)

    return RegressionTreeNode(
        value=value,
        feature_index=best_feature,
        threshold=best_threshold,
        left=_build_regression_tree(
            x[best_mask],
            y[best_mask],
            max_depth=max_depth - 1,
            min_leaf=min_leaf,
            max_splits=max_splits,
        ),
        right=_build_regression_tree(
            x[~best_mask],
            y[~best_mask],
            max_depth=max_depth - 1,
            min_leaf=min_leaf,
            max_splits=max_splits,
        ),
    )


def _train_tree(
    train_samples: Sequence[Sample],
    *,
    feature_names: Sequence[str],
    max_depth: int,
    min_leaf: int,
    max_splits: int,
) -> TreeModel:
    if not train_samples:
        raise RuntimeError("No train samples for tree policy.")
    x = np.asarray(
        [[float(sample.features.get(name, 0.0)) for name in feature_names] for sample in train_samples],
        dtype=float,
    )
    roots_by_action: Dict[str, RegressionTreeNode] = {}
    for action in TARGET_ACTIONS:
        y = np.asarray([sample.utility_by_action[action] for sample in train_samples], dtype=float)
        roots_by_action[action] = _build_regression_tree(
            x,
            y,
            max_depth=max_depth,
            min_leaf=max(1, int(min_leaf)),
            max_splits=max(2, int(max_splits)),
        )
    return TreeModel(feature_names=tuple(feature_names), roots_by_action=roots_by_action)


def _predict_tree_value(node: RegressionTreeNode, x: np.ndarray) -> float:
    while node.feature_index >= 0:
        if x[node.feature_index] <= node.threshold:
            if node.left is None:
                return node.value
            node = node.left
        else:
            if node.right is None:
                return node.value
            node = node.right
    return node.value


def _predict_tree(model: TreeModel, sample: Sample) -> Dict[str, float]:
    x = np.asarray([float(sample.features.get(name, 0.0)) for name in model.feature_names], dtype=float)
    return {
        action: _predict_tree_value(root, x)
        for action, root in model.roots_by_action.items()
    }


def _select_from_scores(scores: Mapping[str, float], *, min_utility: float) -> str:
    action, utility = max(
        {
            ACTION_NONE: 0.0,
            ACTION_B2: float(scores.get(ACTION_B2, float("-inf"))),
            ACTION_B3: float(scores.get(ACTION_B3, float("-inf"))),
        }.items(),
        key=lambda item: (item[1], item[0] == ACTION_NONE, item[0]),
    )
    if utility <= min_utility:
        return ACTION_NONE
    return action


def _select_from_action_probabilities(
    probabilities: Mapping[str, float],
    *,
    min_confidence: float,
) -> str:
    action, probability = max(
        {
            action: float(probabilities.get(action, 0.0))
            for action in ACTION_CLASSES
        }.items(),
        key=lambda item: (item[1], item[0] == ACTION_NONE, item[0]),
    )
    if action == ACTION_NONE or probability < float(min_confidence):
        return ACTION_NONE
    return action


def _policy_mean_utility_from_action_probabilities(
    samples: Sequence[Sample],
    *,
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    min_confidence: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_from_action_probabilities(
            predict_probabilities(sample),
            min_confidence=min_confidence,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_action_confidence_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    confidence_grid: Sequence[float],
    fallback_threshold: float,
) -> Tuple[float, float, float]:
    if not validation_samples or not confidence_grid:
        return fallback_threshold, float("nan"), float("nan")
    best_threshold = float(confidence_grid[0])
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for threshold in confidence_grid:
        score, trigger_rate = _policy_mean_utility_from_action_probabilities(
            validation_samples,
            predict_probabilities=predict_probabilities,
            min_confidence=float(threshold),
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_threshold = float(threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_threshold, best_score, best_trigger_rate


def _select_from_action_probabilities_with_scalar_guard(
    probabilities: Mapping[str, float],
    *,
    risk: float,
    risk_threshold: float,
    base_confidence: float,
    guard_confidence: float,
) -> str:
    confidence = float(guard_confidence) if float(risk) >= float(risk_threshold) else float(base_confidence)
    return _select_from_action_probabilities(probabilities, min_confidence=confidence)


def _policy_mean_utility_from_action_probability_scalar_guard(
    samples: Sequence[Sample],
    *,
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    risk_threshold: float,
    base_confidence: float,
    guard_confidence: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_from_action_probabilities_with_scalar_guard(
            predict_probabilities(sample),
            risk=float(risk_score(sample)),
            risk_threshold=risk_threshold,
            base_confidence=base_confidence,
            guard_confidence=guard_confidence,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_action_probability_scalar_guard_thresholds(
    *,
    validation_samples: Sequence[Sample],
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    base_confidence: float,
    confidence_grid: Sequence[float],
    fallback_guard_confidence: float,
) -> Tuple[float, float, float, float]:
    if not validation_samples:
        return 0.0, fallback_guard_confidence, float("nan"), float("nan")
    risk_grid = _scalar_guard_risk_thresholds(validation_samples, risk_score)
    guard_grid = {float(base_confidence), float(fallback_guard_confidence)}
    guard_grid.update(float(value) for value in confidence_grid if float(value) >= float(base_confidence))
    best_risk_threshold = float(risk_grid[0])
    best_guard_confidence = float(fallback_guard_confidence)
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for risk_threshold in risk_grid:
        for guard_confidence in sorted(guard_grid):
            score, trigger_rate = _policy_mean_utility_from_action_probability_scalar_guard(
                validation_samples,
                predict_probabilities=predict_probabilities,
                risk_score=risk_score,
                risk_threshold=float(risk_threshold),
                base_confidence=base_confidence,
                guard_confidence=float(guard_confidence),
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
            ):
                best_risk_threshold = float(risk_threshold)
                best_guard_confidence = float(guard_confidence)
                best_score = score
                best_trigger_rate = trigger_rate
    return best_risk_threshold, best_guard_confidence, best_score, best_trigger_rate


def _policy_mean_utility_from_action_probability_scalar_veto(
    samples: Sequence[Sample],
    *,
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    risk_threshold: float,
    base_confidence: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        if float(risk_score(sample)) >= float(risk_threshold):
            selected_action = ACTION_NONE
        else:
            selected_action = _select_from_action_probabilities(
                predict_probabilities(sample),
                min_confidence=base_confidence,
            )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_action_probability_scalar_veto_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    base_confidence: float,
) -> Tuple[float, float, float]:
    if not validation_samples:
        return 0.0, float("nan"), float("nan")
    best_risk_threshold = _scalar_guard_risk_thresholds(validation_samples, risk_score)[0]
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for risk_threshold in _scalar_guard_risk_thresholds(validation_samples, risk_score):
        score, trigger_rate = _policy_mean_utility_from_action_probability_scalar_veto(
            validation_samples,
            predict_probabilities=predict_probabilities,
            risk_score=risk_score,
            risk_threshold=float(risk_threshold),
            base_confidence=base_confidence,
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_risk_threshold = float(risk_threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_risk_threshold, best_score, best_trigger_rate


def _select_with_action_probability_safe_ridge_guard(
    probabilities: Mapping[str, float],
    safe_action: str,
    *,
    base_confidence: float,
    mode: str,
) -> str:
    selected = _select_from_action_probabilities(probabilities, min_confidence=base_confidence)
    if mode == "veto":
        return ACTION_NONE if safe_action == ACTION_NONE else selected
    if mode == "b2_downgrade":
        if selected != ACTION_B2:
            return selected
        if safe_action == ACTION_B3:
            return ACTION_B3
        if safe_action == ACTION_NONE:
            return ACTION_NONE
        return selected
    raise ValueError(f"Unknown safe-ridge guard mode: {mode}")


def _policy_mean_utility_from_action_probability_safe_ridge_guard(
    samples: Sequence[Sample],
    *,
    predict_probabilities: Callable[[Sample], Mapping[str, float]],
    safe_action: Callable[[Sample], str],
    base_confidence: float,
    mode: str,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_with_action_probability_safe_ridge_guard(
            predict_probabilities(sample),
            safe_action(sample),
            base_confidence=base_confidence,
            mode=mode,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _policy_mean_utility_from_scores(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    threshold: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_from_scores(predict_scores(sample), min_utility=threshold)
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_utility_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    threshold_grid: Sequence[float],
    fallback_threshold: float,
) -> Tuple[float, float, float]:
    if not validation_samples or not threshold_grid:
        return fallback_threshold, float("nan"), float("nan")
    best_threshold = float(threshold_grid[0])
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for threshold in threshold_grid:
        score, trigger_rate = _policy_mean_utility_from_scores(
            validation_samples,
            predict_scores=predict_scores,
            threshold=float(threshold),
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_threshold = float(threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_threshold, best_score, best_trigger_rate


def _select_b2_from_scores(scores: Mapping[str, float], *, threshold: float) -> str:
    return ACTION_B2 if float(scores.get(ACTION_B2, float("-inf"))) > float(threshold) else ACTION_NONE


def _policy_mean_utility_from_b2_scores(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    threshold: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_b2_from_scores(predict_scores(sample), threshold=threshold)
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_b2_utility_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    threshold_grid: Sequence[float],
    fallback_threshold: float,
) -> Tuple[float, float, float]:
    if not validation_samples or not threshold_grid:
        return fallback_threshold, float("nan"), float("nan")
    best_threshold = float(threshold_grid[0])
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for threshold in threshold_grid:
        score, trigger_rate = _policy_mean_utility_from_b2_scores(
            validation_samples,
            predict_scores=predict_scores,
            threshold=float(threshold),
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_threshold = float(threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_threshold, best_score, best_trigger_rate


def _select_from_scores_per_action(
    scores: Mapping[str, float],
    *,
    thresholds: Mapping[str, float],
) -> str:
    candidates = {ACTION_NONE: 0.0}
    for action in TARGET_ACTIONS:
        score = float(scores.get(action, float("-inf")))
        threshold = float(thresholds.get(action, 0.0))
        if score > threshold:
            candidates[action] = score
    action, utility = max(
        candidates.items(),
        key=lambda item: (item[1], item[0] == ACTION_NONE, item[0]),
    )
    if action == ACTION_NONE or utility <= 0.0:
        return ACTION_NONE
    return action


def _policy_mean_utility_from_scores_per_action(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    thresholds: Mapping[str, float],
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_from_scores_per_action(
            predict_scores(sample),
            thresholds=thresholds,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_action_utility_thresholds(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    threshold_grid: Sequence[float],
    fallback_threshold: float,
) -> Tuple[Dict[str, float], float, float]:
    if not validation_samples or not threshold_grid:
        return {action: fallback_threshold for action in TARGET_ACTIONS}, float("nan"), float("nan")
    best_thresholds = {action: float(threshold_grid[0]) for action in TARGET_ACTIONS}
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    grid = [float(threshold) for threshold in threshold_grid]
    for threshold_b2 in grid:
        for threshold_b3 in grid:
            thresholds = {
                ACTION_B2: threshold_b2,
                ACTION_B3: threshold_b3,
            }
            score, trigger_rate = _policy_mean_utility_from_scores_per_action(
                validation_samples,
                predict_scores=predict_scores,
                thresholds=thresholds,
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
            ):
                best_thresholds = dict(thresholds)
                best_score = score
                best_trigger_rate = trigger_rate
    return best_thresholds, best_score, best_trigger_rate


def _select_from_scores_with_threshold_guard(
    scores: Mapping[str, float],
    *,
    base_threshold: float,
    guard_threshold: float,
    guarded: bool,
) -> str:
    threshold = float(guard_threshold) if guarded else float(base_threshold)
    return _select_from_scores(scores, min_utility=threshold)


def _select_with_b2_action_guard(
    visual_scores: Mapping[str, float],
    learned_scores: Mapping[str, float],
    *,
    visual_threshold: float,
    learned_threshold: float,
    downgrade_threshold: float | None = None,
    mode: str,
) -> str:
    selected = _select_from_scores(visual_scores, min_utility=visual_threshold)
    if selected != ACTION_B2:
        return selected
    learned_selected = _select_from_scores(learned_scores, min_utility=learned_threshold)
    if learned_selected != ACTION_NONE:
        return selected
    if mode == "veto":
        return ACTION_NONE
    if mode == "downgrade":
        b3_score = float(visual_scores.get(ACTION_B3, float("-inf")))
        b3_threshold = float(visual_threshold if downgrade_threshold is None else downgrade_threshold)
        return ACTION_B3 if b3_score > b3_threshold else ACTION_NONE
    raise ValueError(f"Unknown B2 guard mode: {mode}")


def _policy_mean_utility_from_b2_guard(
    samples: Sequence[Sample],
    *,
    predict_visual_scores: Callable[[Sample], Mapping[str, float]],
    predict_learned_scores: Callable[[Sample], Mapping[str, float]],
    visual_threshold: float,
    learned_threshold: float,
    downgrade_threshold: float | None = None,
    mode: str,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_with_b2_action_guard(
            predict_visual_scores(sample),
            predict_learned_scores(sample),
            visual_threshold=visual_threshold,
            learned_threshold=learned_threshold,
            downgrade_threshold=downgrade_threshold,
            mode=mode,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_b2_guard_thresholds(
    *,
    validation_samples: Sequence[Sample],
    predict_visual_scores: Callable[[Sample], Mapping[str, float]],
    predict_learned_scores: Callable[[Sample], Mapping[str, float]],
    visual_threshold: float,
    threshold_grid: Sequence[float],
    fallback_learned_threshold: float,
    fallback_downgrade_threshold: float | None,
    mode: str,
) -> Tuple[float, float | None, float, float]:
    if not validation_samples:
        return fallback_learned_threshold, fallback_downgrade_threshold, float("nan"), float("nan")
    learned_grid = {float(fallback_learned_threshold)}
    learned_grid.update(float(threshold) for threshold in threshold_grid)
    downgrade_grid: set[float | None] = {None}
    if mode == "downgrade":
        downgrade_grid = {float(fallback_downgrade_threshold or visual_threshold)}
        downgrade_grid.update(float(threshold) for threshold in threshold_grid)
    elif mode != "veto":
        raise ValueError(f"Unknown B2 guard mode: {mode}")

    best_learned_threshold = float(fallback_learned_threshold)
    best_downgrade_threshold = fallback_downgrade_threshold if mode == "downgrade" else None
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for learned_threshold in sorted(learned_grid):
        for downgrade_threshold in sorted(downgrade_grid, key=lambda value: float("-inf") if value is None else value):
            score, trigger_rate = _policy_mean_utility_from_b2_guard(
                validation_samples,
                predict_visual_scores=predict_visual_scores,
                predict_learned_scores=predict_learned_scores,
                visual_threshold=visual_threshold,
                learned_threshold=learned_threshold,
                downgrade_threshold=downgrade_threshold,
                mode=mode,
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
            ):
                best_learned_threshold = float(learned_threshold)
                best_downgrade_threshold = downgrade_threshold
                best_score = score
                best_trigger_rate = trigger_rate
    return best_learned_threshold, best_downgrade_threshold, best_score, best_trigger_rate


def _select_with_b2_scalar_guard(
    scores: Mapping[str, float],
    *,
    risk: float,
    risk_threshold: float,
    base_threshold: float,
    downgrade_threshold: float | None = None,
    mode: str,
) -> str:
    selected = _select_from_scores(scores, min_utility=base_threshold)
    if selected != ACTION_B2 or float(risk) < float(risk_threshold):
        return selected
    if mode == "veto":
        return ACTION_NONE
    if mode == "downgrade":
        b3_score = float(scores.get(ACTION_B3, float("-inf")))
        b3_threshold = float(base_threshold if downgrade_threshold is None else downgrade_threshold)
        return ACTION_B3 if b3_score > b3_threshold else ACTION_NONE
    raise ValueError(f"Unknown B2 scalar guard mode: {mode}")


def _policy_mean_utility_from_b2_scalar_guard(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    risk_threshold: float,
    base_threshold: float,
    downgrade_threshold: float | None = None,
    mode: str,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_with_b2_scalar_guard(
            predict_scores(sample),
            risk=float(risk_score(sample)),
            risk_threshold=risk_threshold,
            base_threshold=base_threshold,
            downgrade_threshold=downgrade_threshold,
            mode=mode,
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_b2_scalar_guard_thresholds(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    base_threshold: float,
    threshold_grid: Sequence[float],
    fallback_downgrade_threshold: float | None,
    mode: str,
) -> Tuple[float, float | None, float, float]:
    if not validation_samples:
        return 0.0, fallback_downgrade_threshold, float("nan"), float("nan")
    risk_grid = _scalar_guard_risk_thresholds(validation_samples, risk_score)
    downgrade_grid: set[float | None] = {None}
    if mode == "downgrade":
        downgrade_grid = {float(fallback_downgrade_threshold or base_threshold)}
        downgrade_grid.update(float(threshold) for threshold in threshold_grid)
    elif mode != "veto":
        raise ValueError(f"Unknown B2 scalar guard mode: {mode}")

    best_risk_threshold = float(risk_grid[0])
    best_downgrade_threshold = fallback_downgrade_threshold if mode == "downgrade" else None
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for risk_threshold in risk_grid:
        for downgrade_threshold in sorted(downgrade_grid, key=lambda value: float("-inf") if value is None else value):
            score, trigger_rate = _policy_mean_utility_from_b2_scalar_guard(
                validation_samples,
                predict_scores=predict_scores,
                risk_score=risk_score,
                risk_threshold=float(risk_threshold),
                base_threshold=base_threshold,
                downgrade_threshold=downgrade_threshold,
                mode=mode,
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
            ):
                best_risk_threshold = float(risk_threshold)
                best_downgrade_threshold = downgrade_threshold
                best_score = score
                best_trigger_rate = trigger_rate
    return best_risk_threshold, best_downgrade_threshold, best_score, best_trigger_rate


def _policy_mean_utility_from_threshold_guard(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    is_guarded: Callable[[Sample], bool],
    base_threshold: float,
    guard_threshold: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = _select_from_scores_with_threshold_guard(
            predict_scores(sample),
            base_threshold=base_threshold,
            guard_threshold=guard_threshold,
            guarded=is_guarded(sample),
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _guard_threshold_grid(
    threshold_grid: Sequence[float],
    *,
    base_threshold: float,
    fallback_threshold: float,
) -> List[float]:
    values = {float(base_threshold), float(fallback_threshold)}
    values.update(float(threshold) for threshold in threshold_grid if float(threshold) >= float(base_threshold))
    return sorted(values)


def _select_guard_utility_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    is_guarded: Callable[[Sample], bool],
    base_threshold: float,
    threshold_grid: Sequence[float],
    fallback_threshold: float,
) -> Tuple[float, float, float]:
    if not validation_samples:
        return fallback_threshold, float("nan"), float("nan")
    best_threshold = float(fallback_threshold)
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for guard_threshold in _guard_threshold_grid(
        threshold_grid,
        base_threshold=base_threshold,
        fallback_threshold=fallback_threshold,
    ):
        score, trigger_rate = _policy_mean_utility_from_threshold_guard(
            validation_samples,
            predict_scores=predict_scores,
            is_guarded=is_guarded,
            base_threshold=base_threshold,
            guard_threshold=guard_threshold,
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_threshold = float(guard_threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_threshold, best_score, best_trigger_rate


def _scalar_guard_risk_thresholds(samples: Sequence[Sample], risk_score: Callable[[Sample], float]) -> List[float]:
    if not samples:
        return [0.0]
    scores = np.asarray([float(risk_score(sample)) for sample in samples], dtype=float)
    if scores.size == 0:
        return [0.0]
    quantiles = np.quantile(scores, [0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    values = {float(scores.min()), float(scores.max())}
    values.update(float(value) for value in quantiles)
    return sorted(values)


def _policy_mean_utility_from_scalar_guard(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    risk_threshold: float,
    base_threshold: float,
    guard_threshold: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    return _policy_mean_utility_from_threshold_guard(
        samples,
        predict_scores=predict_scores,
        is_guarded=lambda sample: float(risk_score(sample)) >= float(risk_threshold),
        base_threshold=base_threshold,
        guard_threshold=guard_threshold,
    )


def _select_scalar_guard_thresholds(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    base_threshold: float,
    threshold_grid: Sequence[float],
    fallback_guard_threshold: float,
) -> Tuple[float, float, float, float]:
    if not validation_samples:
        return 0.0, fallback_guard_threshold, float("nan"), float("nan")
    best_risk_threshold = _scalar_guard_risk_thresholds(validation_samples, risk_score)[0]
    best_guard_threshold = float(fallback_guard_threshold)
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for risk_threshold in _scalar_guard_risk_thresholds(validation_samples, risk_score):
        for guard_threshold in _guard_threshold_grid(
            threshold_grid,
            base_threshold=base_threshold,
            fallback_threshold=fallback_guard_threshold,
        ):
            score, trigger_rate = _policy_mean_utility_from_scalar_guard(
                validation_samples,
                predict_scores=predict_scores,
                risk_score=risk_score,
                risk_threshold=risk_threshold,
                base_threshold=base_threshold,
                guard_threshold=guard_threshold,
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
            ):
                best_risk_threshold = float(risk_threshold)
                best_guard_threshold = float(guard_threshold)
                best_score = score
                best_trigger_rate = trigger_rate
    return best_risk_threshold, best_guard_threshold, best_score, best_trigger_rate


def _policy_mean_utility_from_veto_guard(
    samples: Sequence[Sample],
    *,
    predict_scores: Callable[[Sample], Mapping[str, float]],
    is_vetoed: Callable[[Sample], bool],
    base_threshold: float,
) -> Tuple[float, float]:
    if not samples:
        return float("-inf"), 0.0
    total = 0.0
    trigger_count = 0
    for sample in samples:
        selected_action = (
            ACTION_NONE
            if is_vetoed(sample)
            else _select_from_scores(predict_scores(sample), min_utility=base_threshold)
        )
        if selected_action != ACTION_NONE:
            trigger_count += 1
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(samples)), trigger_count / float(len(samples))


def _select_scalar_veto_threshold(
    *,
    validation_samples: Sequence[Sample],
    predict_scores: Callable[[Sample], Mapping[str, float]],
    risk_score: Callable[[Sample], float],
    base_threshold: float,
) -> Tuple[float, float, float]:
    if not validation_samples:
        return 0.0, float("nan"), float("nan")
    best_risk_threshold = _scalar_guard_risk_thresholds(validation_samples, risk_score)[0]
    best_score = float("-inf")
    best_trigger_rate = float("inf")
    for risk_threshold in _scalar_guard_risk_thresholds(validation_samples, risk_score):
        score, trigger_rate = _policy_mean_utility_from_veto_guard(
            validation_samples,
            predict_scores=predict_scores,
            is_vetoed=lambda sample, threshold=risk_threshold: float(risk_score(sample)) >= float(threshold),
            base_threshold=base_threshold,
        )
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and trigger_rate < best_trigger_rate
        ):
            best_risk_threshold = float(risk_threshold)
            best_score = score
            best_trigger_rate = trigger_rate
    return best_risk_threshold, best_score, best_trigger_rate


def _mean_utility_by_action(samples: Sequence[Sample]) -> Dict[str, float]:
    return {
        action: sum(sample.utility_by_action[action] for sample in samples) / float(len(samples))
        for action in TARGET_ACTIONS
    }


def _scenario_mean_utilities(samples: Sequence[Sample]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.scenario].append(sample)
    return {
        scenario: _mean_utility_by_action(group_samples)
        for scenario, group_samples in grouped.items()
    }


def _load_scenario_bank_scores(args: argparse.Namespace) -> Dict[str, Dict[str, float]]:
    path = args.scenario_delta_csv
    if path is None:
        path = args.backend_root.expanduser().resolve() / "_analysis" / "delta_vs_b0.csv"
    path = path.expanduser().resolve()
    if not path.is_file():
        return {}

    out: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in _read_csv(path):
        source_action = str(row.get("action_id", ""))
        if source_action not in {"B2", "B3"}:
            continue
        scenario = str(row.get("scenario", ""))
        delta_precision = _safe_float(row.get("delta_precision_vs_b0", row.get("delta_precision")))
        delta_recall = _safe_float(row.get("delta_recall_vs_b0", row.get("delta_recall")))
        delta_small_recall = _safe_float(row.get("delta_small_recall_vs_b0", row.get("delta_small_recall")))
        delta_f1 = _safe_float(row.get("delta_f1_vs_b0", row.get("delta_f1")))
        extra_latency_ms = _safe_float(row.get("delta_latency_ms_vs_b0", row.get("extra_latency_ms")))
        extra_payload_bytes = _safe_float(row.get("delta_payload_bytes_vs_b0", row.get("extra_payload_bytes")))
        if source_action == "B2":
            action = ACTION_B2
            predicted_delta_quality = 0.5 * delta_recall + 0.5 * delta_small_recall
        else:
            action = ACTION_B3
            predicted_delta_quality = delta_f1
        utility = (
            predicted_delta_quality
            - args.precision_penalty_weight * max(0.0, -delta_precision)
            - args.lambda_latency * extra_latency_ms
            - args.lambda_payload * extra_payload_bytes
        )
        out[scenario][action] = utility
    return {scenario: dict(scores) for scenario, scores in out.items()}


def _evaluate_policies(
    samples: Sequence[Sample],
    *,
    train_samples: Sequence[Sample],
    validation_samples: Sequence[Sample],
    final_refit_samples: Sequence[Sample] | None = None,
    scenario_bank_scores: Mapping[str, Mapping[str, float]],
    min_utility: float,
    ridge_alpha: float,
    ridge_alpha_grid: Sequence[float],
    latent_ridge_alpha_grid: Sequence[float],
    utility_threshold_grid: Sequence[float],
    tree_max_depth: int,
    tree_min_leaf: int,
    tree_max_splits: int,
    learned_state_epochs: int,
    learned_state_lr: float,
    learned_state_l2: float,
    action_classifier_epochs: int,
    action_classifier_lr: float,
    action_classifier_l2: float,
    action_classifier_weight_scale: float,
    action_confidence_threshold_grid: Sequence[float],
    blur_guard_laplacian_log_max: float,
    blur_guard_contrast_min: float,
    blur_guard_haze_max: float,
    blur_guard_utility_threshold: float,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_feature_names = _base_feature_names(samples)
    latent_feature_names = _latent_feature_names(samples)
    latent_enabled = bool(latent_feature_names)
    visual_feature_names = _exclude_latent_feature_names(all_feature_names)
    hybrid_feature_names = _hybrid_feature_names(samples) if latent_enabled else []
    detection_feature_names = [name for name in visual_feature_names if not name.startswith("img_")]
    state_feature_names = _visual_state_feature_names(samples)
    scenario_names = _scenario_names(samples)
    alpha_detection_no_scenario, val_score_detection_no_scenario = _select_alpha(
        train_samples=train_samples,
        validation_samples=validation_samples,
        feature_names=detection_feature_names,
        scenario_names=(),
        alpha_grid=ridge_alpha_grid,
        fallback_alpha=ridge_alpha,
        min_utility=min_utility,
    )
    alpha_visual_no_scenario, val_score_visual_no_scenario = _select_alpha(
        train_samples=train_samples,
        validation_samples=validation_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        alpha_grid=ridge_alpha_grid,
        fallback_alpha=ridge_alpha,
        min_utility=min_utility,
    )
    alpha_with_scenario, val_score_with_scenario = _select_alpha(
        train_samples=train_samples,
        validation_samples=validation_samples,
        feature_names=visual_feature_names,
        scenario_names=scenario_names,
        alpha_grid=ridge_alpha_grid,
        fallback_alpha=ridge_alpha,
        min_utility=min_utility,
    )
    state_train_model = _train_scenario_centroid(train_samples, feature_names=state_feature_names)
    train_state_samples = [_with_estimated_state(sample, state_train_model) for sample in train_samples]
    validation_state_samples = [_with_estimated_state(sample, state_train_model) for sample in validation_samples]
    estimated_state_feature_names = _visual_augmented_feature_names(train_state_samples + validation_state_samples)
    alpha_estimated_state, val_score_estimated_state = _select_alpha(
        train_samples=train_state_samples,
        validation_samples=validation_state_samples,
        feature_names=estimated_state_feature_names,
        scenario_names=(),
        alpha_grid=ridge_alpha_grid,
        fallback_alpha=ridge_alpha,
        min_utility=min_utility,
    )
    learned_train_model = _train_learned_state(
        train_samples,
        feature_names=state_feature_names,
        epochs=learned_state_epochs,
        lr=learned_state_lr,
        l2=learned_state_l2,
    )
    train_learned_samples = [_with_learned_state(sample, learned_train_model) for sample in train_samples]
    validation_learned_samples = [
        _with_learned_state(sample, learned_train_model)
        for sample in validation_samples
    ]
    learned_state_feature_names = _visual_augmented_feature_names(train_learned_samples + validation_learned_samples)
    alpha_learned_state, val_score_learned_state = _select_alpha(
        train_samples=train_learned_samples,
        validation_samples=validation_learned_samples,
        feature_names=learned_state_feature_names,
        scenario_names=(),
        alpha_grid=ridge_alpha_grid,
        fallback_alpha=ridge_alpha,
        min_utility=min_utility,
    )
    if latent_enabled:
        latent_ood_train_model = _train_scenario_centroid(
            train_samples,
            feature_names=latent_feature_names,
        )
        alpha_yolo_latent, val_score_yolo_latent = _select_alpha(
            train_samples=train_samples,
            validation_samples=validation_samples,
            feature_names=latent_feature_names,
            scenario_names=(),
            alpha_grid=latent_ridge_alpha_grid,
            fallback_alpha=ridge_alpha,
            min_utility=min_utility,
        )
        train_latent_learned_samples = [_with_learned_state(sample, learned_train_model) for sample in train_samples]
        validation_latent_learned_samples = [
            _with_learned_state(sample, learned_train_model)
            for sample in validation_samples
        ]
        latent_state_feature_names = _latent_state_feature_names(
            train_latent_learned_samples + validation_latent_learned_samples
        )
        hybrid_state_feature_names = _hybrid_state_feature_names(
            train_latent_learned_samples + validation_latent_learned_samples
        )
        alpha_yolo_latent_state, val_score_yolo_latent_state = _select_alpha(
            train_samples=train_latent_learned_samples,
            validation_samples=validation_latent_learned_samples,
            feature_names=latent_state_feature_names,
            scenario_names=(),
            alpha_grid=latent_ridge_alpha_grid,
            fallback_alpha=ridge_alpha,
            min_utility=min_utility,
        )
        alpha_hybrid, val_score_hybrid = _select_alpha(
            train_samples=train_samples,
            validation_samples=validation_samples,
            feature_names=hybrid_feature_names,
            scenario_names=(),
            alpha_grid=latent_ridge_alpha_grid,
            fallback_alpha=ridge_alpha,
            min_utility=min_utility,
        )
        alpha_hybrid_state, val_score_hybrid_state = _select_alpha(
            train_samples=train_latent_learned_samples,
            validation_samples=validation_latent_learned_samples,
            feature_names=hybrid_state_feature_names,
            scenario_names=(),
            alpha_grid=latent_ridge_alpha_grid,
            fallback_alpha=ridge_alpha,
            min_utility=min_utility,
        )
    else:
        alpha_yolo_latent = ridge_alpha
        val_score_yolo_latent = float("nan")
        alpha_yolo_latent_state = ridge_alpha
        val_score_yolo_latent_state = float("nan")
        alpha_hybrid = ridge_alpha
        val_score_hybrid = float("nan")
        alpha_hybrid_state = ridge_alpha
        val_score_hybrid_state = float("nan")
        train_latent_learned_samples = []
        validation_latent_learned_samples = []
        latent_state_feature_names = []
        hybrid_state_feature_names = []
        latent_ood_train_model = None

    ridge_detection_for_threshold = _train_ridge(
        train_samples,
        feature_names=detection_feature_names,
        scenario_names=(),
        alpha=alpha_detection_no_scenario,
    )
    threshold_detection_no_scenario, threshold_score_detection, threshold_trigger_detection = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_detection_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    ridge_visual_for_threshold = _train_ridge(
        train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        alpha=alpha_visual_no_scenario,
    )
    threshold_visual_no_scenario, threshold_score_visual, threshold_trigger_visual = _select_utility_threshold(
        validation_samples=validation_samples,
        predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
        threshold_grid=utility_threshold_grid,
        fallback_threshold=min_utility,
    )
    ridge_with_scenario_for_threshold = _train_ridge(
        train_samples,
        feature_names=visual_feature_names,
        scenario_names=scenario_names,
        alpha=alpha_with_scenario,
    )
    threshold_with_scenario, threshold_score_with_scenario, threshold_trigger_with_scenario = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_with_scenario_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    ridge_estimated_state_for_threshold = _train_ridge(
        train_state_samples,
        feature_names=estimated_state_feature_names,
        scenario_names=(),
        alpha=alpha_estimated_state,
    )
    threshold_estimated_state, threshold_score_estimated_state, threshold_trigger_estimated_state = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(
                ridge_estimated_state_for_threshold,
                _with_estimated_state(sample, state_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    ridge_learned_state_for_threshold = _train_ridge(
        train_learned_samples,
        feature_names=learned_state_feature_names,
        scenario_names=(),
        alpha=alpha_learned_state,
    )
    threshold_learned_state, threshold_score_learned_state, threshold_trigger_learned_state = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(
                ridge_learned_state_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    if latent_enabled:
        ridge_yolo_latent_for_threshold = _train_ridge(
            train_samples,
            feature_names=latent_feature_names,
            scenario_names=(),
            alpha=alpha_yolo_latent,
        )
        threshold_yolo_latent, threshold_score_yolo_latent, threshold_trigger_yolo_latent = (
            _select_utility_threshold(
                validation_samples=validation_samples,
                predict_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),
                threshold_grid=utility_threshold_grid,
                fallback_threshold=min_utility,
            )
        )
        ridge_yolo_latent_state_for_threshold = _train_ridge(
            train_latent_learned_samples,
            feature_names=latent_state_feature_names,
            scenario_names=(),
            alpha=alpha_yolo_latent_state,
        )
        threshold_yolo_latent_state, threshold_score_yolo_latent_state, threshold_trigger_yolo_latent_state = (
            _select_utility_threshold(
                validation_samples=validation_samples,
                predict_scores=lambda sample: _predict_ridge(
                    ridge_yolo_latent_state_for_threshold,
                    _with_learned_state(sample, learned_train_model),
                ),
                threshold_grid=utility_threshold_grid,
                fallback_threshold=min_utility,
            )
        )
        ridge_hybrid_for_threshold = _train_ridge(
            train_samples,
            feature_names=hybrid_feature_names,
            scenario_names=(),
            alpha=alpha_hybrid,
        )
        threshold_hybrid, threshold_score_hybrid, threshold_trigger_hybrid = _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_hybrid_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
        ridge_hybrid_state_for_threshold = _train_ridge(
            train_latent_learned_samples,
            feature_names=hybrid_state_feature_names,
            scenario_names=(),
            alpha=alpha_hybrid_state,
        )
        threshold_hybrid_state, threshold_score_hybrid_state, threshold_trigger_hybrid_state = (
            _select_utility_threshold(
                validation_samples=validation_samples,
                predict_scores=lambda sample: _predict_ridge(
                    ridge_hybrid_state_for_threshold,
                    _with_learned_state(sample, learned_train_model),
                ),
                threshold_grid=utility_threshold_grid,
                fallback_threshold=min_utility,
            )
        )
        target_light_b2_threshold, target_light_b2_score, target_light_b2_trigger = _select_b2_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(
                ridge_hybrid_state_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    else:
        ridge_yolo_latent_for_threshold = None
        ridge_yolo_latent_state_for_threshold = None
        ridge_hybrid_for_threshold = None
        ridge_hybrid_state_for_threshold = None
        threshold_yolo_latent = min_utility
        threshold_score_yolo_latent = float("nan")
        threshold_trigger_yolo_latent = float("nan")
        threshold_yolo_latent_state = min_utility
        threshold_score_yolo_latent_state = float("nan")
        threshold_trigger_yolo_latent_state = float("nan")
        threshold_hybrid = min_utility
        threshold_score_hybrid = float("nan")
        threshold_trigger_hybrid = float("nan")
        threshold_hybrid_state = min_utility
        threshold_score_hybrid_state = float("nan")
        threshold_trigger_hybrid_state = float("nan")
        target_light_b2_threshold, target_light_b2_score, target_light_b2_trigger = _select_b2_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    action_thresholds_detection_no_scenario, action_threshold_score_detection, action_threshold_trigger_detection = (
        _select_action_utility_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_detection_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    action_thresholds_visual_no_scenario, action_threshold_score_visual, action_threshold_trigger_visual = (
        _select_action_utility_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    action_thresholds_with_scenario, action_threshold_score_with_scenario, action_threshold_trigger_with_scenario = (
        _select_action_utility_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_with_scenario_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    action_thresholds_estimated_state, action_threshold_score_estimated_state, action_threshold_trigger_estimated_state = (
        _select_action_utility_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(
                ridge_estimated_state_for_threshold,
                _with_estimated_state(sample, state_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    action_thresholds_learned_state, action_threshold_score_learned_state, action_threshold_trigger_learned_state = (
        _select_action_utility_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(
                ridge_learned_state_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )

    def _validation_learned_scores(sample: Sample) -> Mapping[str, float]:
        return _predict_ridge(
            ridge_learned_state_for_threshold,
            _with_learned_state(sample, learned_train_model),
        )

    def _validation_learned_none_guard(sample: Sample) -> bool:
        return _select_from_scores(
            _validation_learned_scores(sample),
            min_utility=threshold_learned_state,
        ) == ACTION_NONE

    learned_none_guard_threshold, learned_none_guard_score, learned_none_guard_trigger = (
        _select_guard_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            is_guarded=_validation_learned_none_guard,
            base_threshold=threshold_visual_no_scenario,
            threshold_grid=utility_threshold_grid,
            fallback_threshold=blur_guard_utility_threshold,
        )
    )
    learned_low_utility_risk_threshold, learned_low_utility_guard_threshold, learned_low_utility_guard_score, learned_low_utility_guard_trigger = (
        _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: -max(_validation_learned_scores(sample).values()),
            base_threshold=threshold_visual_no_scenario,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
    )
    learned_entropy_risk_threshold, learned_entropy_guard_threshold, learned_entropy_guard_score, learned_entropy_guard_trigger = (
        _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: float(
                _with_learned_state(sample, learned_train_model).features.get("learned_scenario_entropy", 0.0)
            ),
            base_threshold=threshold_visual_no_scenario,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
    )
    ood_distance_risk_threshold, ood_distance_guard_threshold, ood_distance_guard_score, ood_distance_guard_trigger = (
        _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: float(
                _with_estimated_state(sample, state_train_model).features.get("est_scenario_distance_min", 0.0)
            ),
            base_threshold=threshold_visual_no_scenario,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
    )
    learned_none_veto_score, learned_none_veto_trigger = _policy_mean_utility_from_veto_guard(
        validation_samples,
        predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
        is_vetoed=_validation_learned_none_guard,
        base_threshold=threshold_visual_no_scenario,
    )
    b2_learned_none_veto_score, b2_learned_none_veto_trigger = _policy_mean_utility_from_b2_guard(
        validation_samples,
        predict_visual_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
        predict_learned_scores=_validation_learned_scores,
        visual_threshold=threshold_visual_no_scenario,
        learned_threshold=threshold_learned_state,
        mode="veto",
    )
    b2_learned_none_downgrade_score, b2_learned_none_downgrade_trigger = _policy_mean_utility_from_b2_guard(
        validation_samples,
        predict_visual_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
        predict_learned_scores=_validation_learned_scores,
        visual_threshold=threshold_visual_no_scenario,
        learned_threshold=threshold_learned_state,
        downgrade_threshold=threshold_visual_no_scenario,
        mode="downgrade",
    )
    if latent_enabled:
        def _validation_yolo_latent_state_scores(sample: Sample) -> Mapping[str, float]:
            assert ridge_yolo_latent_state_for_threshold is not None
            return _predict_ridge(
                ridge_yolo_latent_state_for_threshold,
                _with_learned_state(sample, learned_train_model),
            )

        def _validation_hybrid_state_scores(sample: Sample) -> Mapping[str, float]:
            assert ridge_hybrid_state_for_threshold is not None
            return _predict_ridge(
                ridge_hybrid_state_for_threshold,
                _with_learned_state(sample, learned_train_model),
            )

        def _validation_latent_ood_risk(sample: Sample) -> float:
            assert latent_ood_train_model is not None
            return float(
                _estimated_state_features(latent_ood_train_model, sample).get("est_scenario_distance_min", 0.0)
            )

        def _blur_risk(sample: Sample) -> float:
            return -float(sample.features.get("img_laplacian_log", 0.0))

        def _fog_risk(sample: Sample) -> float:
            return float(sample.features.get("img_haze_proxy", 0.0))

        b2_yolo_latent_downgrade_score, b2_yolo_latent_downgrade_trigger = _policy_mean_utility_from_b2_guard(
            validation_samples,
            predict_visual_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),  # type: ignore[arg-type]
            predict_learned_scores=_validation_yolo_latent_state_scores,
            visual_threshold=threshold_yolo_latent,
            learned_threshold=threshold_yolo_latent_state,
            downgrade_threshold=threshold_yolo_latent,
            mode="downgrade",
        )
        (
            b2_yolo_latent_downgrade_guard_threshold,
            b2_yolo_latent_downgrade_b3_threshold,
            b2_yolo_latent_downgrade_guard_score,
            b2_yolo_latent_downgrade_guard_trigger,
        ) = _select_b2_guard_thresholds(
            validation_samples=validation_samples,
            predict_visual_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),  # type: ignore[arg-type]
            predict_learned_scores=_validation_yolo_latent_state_scores,
            visual_threshold=threshold_yolo_latent,
            threshold_grid=utility_threshold_grid,
            fallback_learned_threshold=threshold_yolo_latent_state,
            fallback_downgrade_threshold=threshold_yolo_latent,
            mode="downgrade",
        )
        (
            latent_state_ood_risk_threshold,
            latent_state_ood_guard_threshold,
            latent_state_ood_guard_score,
            latent_state_ood_guard_trigger,
        ) = _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=_validation_yolo_latent_state_scores,
            risk_score=_validation_latent_ood_risk,
            base_threshold=threshold_yolo_latent_state,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
        (
            latent_state_blur_risk_threshold,
            latent_state_blur_guard_threshold,
            latent_state_blur_guard_score,
            latent_state_blur_guard_trigger,
        ) = _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=_validation_yolo_latent_state_scores,
            risk_score=_blur_risk,
            base_threshold=threshold_yolo_latent_state,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
        (
            latent_state_fog_risk_threshold,
            latent_state_fog_guard_threshold,
            latent_state_fog_guard_score,
            latent_state_fog_guard_trigger,
        ) = _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=_validation_yolo_latent_state_scores,
            risk_score=_fog_risk,
            base_threshold=threshold_yolo_latent_state,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
        (
            hybrid_state_blur_risk_threshold,
            hybrid_state_blur_guard_threshold,
            hybrid_state_blur_guard_score,
            hybrid_state_blur_guard_trigger,
        ) = _select_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=_validation_hybrid_state_scores,
            risk_score=_blur_risk,
            base_threshold=threshold_hybrid_state,
            threshold_grid=utility_threshold_grid,
            fallback_guard_threshold=blur_guard_utility_threshold,
        )
        (
            b2_latent_ood_risk_threshold,
            b2_latent_ood_downgrade_threshold,
            b2_latent_ood_downgrade_score,
            b2_latent_ood_downgrade_trigger,
        ) = _select_b2_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),  # type: ignore[arg-type]
            risk_score=_validation_latent_ood_risk,
            base_threshold=threshold_yolo_latent,
            threshold_grid=utility_threshold_grid,
            fallback_downgrade_threshold=threshold_yolo_latent,
            mode="downgrade",
        )
        (
            b2_latent_blur_risk_threshold,
            b2_latent_blur_downgrade_threshold,
            b2_latent_blur_downgrade_score,
            b2_latent_blur_downgrade_trigger,
        ) = _select_b2_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),  # type: ignore[arg-type]
            risk_score=_blur_risk,
            base_threshold=threshold_yolo_latent,
            threshold_grid=utility_threshold_grid,
            fallback_downgrade_threshold=threshold_yolo_latent,
            mode="downgrade",
        )
        (
            b2_latent_fog_risk_threshold,
            b2_latent_fog_downgrade_threshold,
            b2_latent_fog_downgrade_score,
            b2_latent_fog_downgrade_trigger,
        ) = _select_b2_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_yolo_latent_for_threshold, sample),  # type: ignore[arg-type]
            risk_score=_fog_risk,
            base_threshold=threshold_yolo_latent,
            threshold_grid=utility_threshold_grid,
            fallback_downgrade_threshold=threshold_yolo_latent,
            mode="downgrade",
        )
    else:
        b2_yolo_latent_downgrade_score = float("nan")
        b2_yolo_latent_downgrade_trigger = float("nan")
        b2_yolo_latent_downgrade_guard_threshold = float("nan")
        b2_yolo_latent_downgrade_b3_threshold = float("nan")
        b2_yolo_latent_downgrade_guard_score = float("nan")
        b2_yolo_latent_downgrade_guard_trigger = float("nan")
        latent_state_ood_risk_threshold = float("nan")
        latent_state_ood_guard_threshold = float("nan")
        latent_state_ood_guard_score = float("nan")
        latent_state_ood_guard_trigger = float("nan")
        latent_state_blur_risk_threshold = float("nan")
        latent_state_blur_guard_threshold = float("nan")
        latent_state_blur_guard_score = float("nan")
        latent_state_blur_guard_trigger = float("nan")
        latent_state_fog_risk_threshold = float("nan")
        latent_state_fog_guard_threshold = float("nan")
        latent_state_fog_guard_score = float("nan")
        latent_state_fog_guard_trigger = float("nan")
        hybrid_state_blur_risk_threshold = float("nan")
        hybrid_state_blur_guard_threshold = float("nan")
        hybrid_state_blur_guard_score = float("nan")
        hybrid_state_blur_guard_trigger = float("nan")
        b2_latent_ood_risk_threshold = float("nan")
        b2_latent_ood_downgrade_threshold = float("nan")
        b2_latent_ood_downgrade_score = float("nan")
        b2_latent_ood_downgrade_trigger = float("nan")
        b2_latent_blur_risk_threshold = float("nan")
        b2_latent_blur_downgrade_threshold = float("nan")
        b2_latent_blur_downgrade_score = float("nan")
        b2_latent_blur_downgrade_trigger = float("nan")
        b2_latent_fog_risk_threshold = float("nan")
        b2_latent_fog_downgrade_threshold = float("nan")
        b2_latent_fog_downgrade_score = float("nan")
        b2_latent_fog_downgrade_trigger = float("nan")
    b2_learned_none_veto_guard_threshold, _, b2_learned_none_veto_guard_score, b2_learned_none_veto_guard_trigger = (
        _select_b2_guard_thresholds(
            validation_samples=validation_samples,
            predict_visual_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            predict_learned_scores=_validation_learned_scores,
            visual_threshold=threshold_visual_no_scenario,
            threshold_grid=utility_threshold_grid,
            fallback_learned_threshold=threshold_learned_state,
            fallback_downgrade_threshold=None,
            mode="veto",
        )
    )
    (
        b2_learned_none_downgrade_guard_threshold,
        b2_learned_none_downgrade_b3_threshold,
        b2_learned_none_downgrade_guard_score,
        b2_learned_none_downgrade_guard_trigger,
    ) = _select_b2_guard_thresholds(
        validation_samples=validation_samples,
        predict_visual_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
        predict_learned_scores=_validation_learned_scores,
        visual_threshold=threshold_visual_no_scenario,
        threshold_grid=utility_threshold_grid,
        fallback_learned_threshold=threshold_learned_state,
        fallback_downgrade_threshold=threshold_visual_no_scenario,
        mode="downgrade",
    )
    learned_low_utility_veto_risk_threshold, learned_low_utility_veto_score, learned_low_utility_veto_trigger = (
        _select_scalar_veto_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: -max(_validation_learned_scores(sample).values()),
            base_threshold=threshold_visual_no_scenario,
        )
    )
    learned_entropy_veto_risk_threshold, learned_entropy_veto_score, learned_entropy_veto_trigger = (
        _select_scalar_veto_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: float(
                _with_learned_state(sample, learned_train_model).features.get("learned_scenario_entropy", 0.0)
            ),
            base_threshold=threshold_visual_no_scenario,
        )
    )
    ood_distance_veto_risk_threshold, ood_distance_veto_score, ood_distance_veto_trigger = (
        _select_scalar_veto_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_ridge(ridge_visual_for_threshold, sample),
            risk_score=lambda sample: float(
                _with_estimated_state(sample, state_train_model).features.get("est_scenario_distance_min", 0.0)
            ),
            base_threshold=threshold_visual_no_scenario,
        )
    )

    action_visual_unweighted_for_threshold = _train_action_classifier(
        train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="uniform",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_visual_oracle_for_threshold = _train_action_classifier(
        train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="oracle_utility",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_visual_regret_for_threshold = _train_action_classifier(
        train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="regret_margin",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_learned_regret_for_threshold = _train_action_classifier(
        train_learned_samples,
        feature_names=learned_state_feature_names,
        scenario_names=(),
        weight_mode="regret_margin",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    if latent_enabled:
        action_hybrid_learned_regret_for_threshold = _train_action_classifier(
            train_latent_learned_samples,
            feature_names=hybrid_state_feature_names,
            scenario_names=(),
            weight_mode="regret_margin",
            weight_scale=action_classifier_weight_scale,
            epochs=action_classifier_epochs,
            lr=action_classifier_lr,
            l2=action_classifier_l2,
        )
    else:
        action_hybrid_learned_regret_for_threshold = None
    action_visual_unweighted_confidence, action_visual_unweighted_score, action_visual_unweighted_trigger = (
        _select_action_confidence_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_visual_unweighted_for_threshold,
                sample,
            ),
            confidence_grid=action_confidence_threshold_grid,
            fallback_threshold=0.0,
        )
    )
    action_visual_oracle_confidence, action_visual_oracle_score, action_visual_oracle_trigger = (
        _select_action_confidence_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_visual_oracle_for_threshold,
                sample,
            ),
            confidence_grid=action_confidence_threshold_grid,
            fallback_threshold=0.0,
        )
    )
    action_visual_regret_confidence, action_visual_regret_score, action_visual_regret_trigger = (
        _select_action_confidence_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_visual_regret_for_threshold,
                sample,
            ),
            confidence_grid=action_confidence_threshold_grid,
            fallback_threshold=0.0,
        )
    )
    action_learned_regret_confidence, action_learned_regret_score, action_learned_regret_trigger = (
        _select_action_confidence_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_learned_regret_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            confidence_grid=action_confidence_threshold_grid,
            fallback_threshold=0.0,
        )
    )
    if latent_enabled:
        assert action_hybrid_learned_regret_for_threshold is not None
        (
            action_hybrid_learned_regret_confidence,
            action_hybrid_learned_regret_score,
            action_hybrid_learned_regret_trigger,
        ) = _select_action_confidence_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_hybrid_learned_regret_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            confidence_grid=action_confidence_threshold_grid,
            fallback_threshold=0.0,
        )
        (
            action_hybrid_blur_veto_risk_threshold,
            action_hybrid_blur_veto_score,
            action_hybrid_blur_veto_trigger,
        ) = _select_action_probability_scalar_veto_threshold(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_hybrid_learned_regret_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            risk_score=_blur_risk,
            base_confidence=action_hybrid_learned_regret_confidence,
        )
        (
            action_hybrid_blur_guard_risk_threshold,
            action_hybrid_blur_guard_confidence,
            action_hybrid_blur_guard_score,
            action_hybrid_blur_guard_trigger,
        ) = _select_action_probability_scalar_guard_thresholds(
            validation_samples=validation_samples,
            predict_probabilities=lambda sample: _predict_action_classifier(
                action_hybrid_learned_regret_for_threshold,
                _with_learned_state(sample, learned_train_model),
            ),
            risk_score=_blur_risk,
            base_confidence=action_hybrid_learned_regret_confidence,
            confidence_grid=action_confidence_threshold_grid,
            fallback_guard_confidence=0.8,
        )

        def _validation_hybrid_blur_guard_action(sample: Sample) -> str:
            return _select_from_scores_with_threshold_guard(
                _validation_hybrid_state_scores(sample),
                base_threshold=threshold_hybrid_state,
                guard_threshold=hybrid_state_blur_guard_threshold,
                guarded=float(_blur_risk(sample)) >= float(hybrid_state_blur_risk_threshold),
            )

        action_hybrid_safe_ridge_veto_score, action_hybrid_safe_ridge_veto_trigger = (
            _policy_mean_utility_from_action_probability_safe_ridge_guard(
                validation_samples,
                predict_probabilities=lambda sample: _predict_action_classifier(
                    action_hybrid_learned_regret_for_threshold,
                    _with_learned_state(sample, learned_train_model),
                ),
                safe_action=_validation_hybrid_blur_guard_action,
                base_confidence=action_hybrid_learned_regret_confidence,
                mode="veto",
            )
        )
        action_hybrid_b2_safe_ridge_downgrade_score, action_hybrid_b2_safe_ridge_downgrade_trigger = (
            _policy_mean_utility_from_action_probability_safe_ridge_guard(
                validation_samples,
                predict_probabilities=lambda sample: _predict_action_classifier(
                    action_hybrid_learned_regret_for_threshold,
                    _with_learned_state(sample, learned_train_model),
                ),
                safe_action=_validation_hybrid_blur_guard_action,
                base_confidence=action_hybrid_learned_regret_confidence,
                mode="b2_downgrade",
            )
        )
    else:
        action_hybrid_learned_regret_confidence = 0.0
        action_hybrid_learned_regret_score = float("nan")
        action_hybrid_learned_regret_trigger = float("nan")
        action_hybrid_blur_veto_risk_threshold = float("nan")
        action_hybrid_blur_veto_score = float("nan")
        action_hybrid_blur_veto_trigger = float("nan")
        action_hybrid_blur_guard_risk_threshold = float("nan")
        action_hybrid_blur_guard_confidence = float("nan")
        action_hybrid_blur_guard_score = float("nan")
        action_hybrid_blur_guard_trigger = float("nan")
        action_hybrid_safe_ridge_veto_score = float("nan")
        action_hybrid_safe_ridge_veto_trigger = float("nan")
        action_hybrid_b2_safe_ridge_downgrade_score = float("nan")
        action_hybrid_b2_safe_ridge_downgrade_trigger = float("nan")
    tree_visual_for_threshold = _train_tree(
        train_samples,
        feature_names=visual_feature_names,
        max_depth=tree_max_depth,
        min_leaf=tree_min_leaf,
        max_splits=tree_max_splits,
    )
    threshold_tree_visual, threshold_score_tree_visual, threshold_trigger_tree_visual = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_tree(tree_visual_for_threshold, sample),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )
    tree_estimated_state_for_threshold = _train_tree(
        train_state_samples,
        feature_names=estimated_state_feature_names,
        max_depth=tree_max_depth,
        min_leaf=tree_min_leaf,
        max_splits=tree_max_splits,
    )
    threshold_tree_estimated_state, threshold_score_tree_estimated_state, threshold_trigger_tree_estimated_state = (
        _select_utility_threshold(
            validation_samples=validation_samples,
            predict_scores=lambda sample: _predict_tree(
                tree_estimated_state_for_threshold,
                _with_estimated_state(sample, state_train_model),
            ),
            threshold_grid=utility_threshold_grid,
            fallback_threshold=min_utility,
        )
    )

    final_train_samples = (
        list(train_samples) + list(validation_samples)
        if final_refit_samples is None
        else list(final_refit_samples)
    )
    ridge_detection_no_scenario = _train_ridge(
        final_train_samples,
        feature_names=detection_feature_names,
        scenario_names=(),
        alpha=alpha_detection_no_scenario,
    )
    ridge_visual_no_scenario = _train_ridge(
        final_train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        alpha=alpha_visual_no_scenario,
    )
    ridge_with_scenario = _train_ridge(
        final_train_samples,
        feature_names=visual_feature_names,
        scenario_names=scenario_names,
        alpha=alpha_with_scenario,
    )
    final_state_model = _train_scenario_centroid(final_train_samples, feature_names=state_feature_names)
    final_train_state_samples = [_with_estimated_state(sample, final_state_model) for sample in final_train_samples]
    final_estimated_state_feature_names = _visual_augmented_feature_names(final_train_state_samples)
    ridge_visual_estimated_state = _train_ridge(
        final_train_state_samples,
        feature_names=final_estimated_state_feature_names,
        scenario_names=(),
        alpha=alpha_estimated_state,
    )
    final_learned_model = _train_learned_state(
        final_train_samples,
        feature_names=state_feature_names,
        epochs=learned_state_epochs,
        lr=learned_state_lr,
        l2=learned_state_l2,
    )
    final_train_learned_samples = [
        _with_learned_state(sample, final_learned_model)
        for sample in final_train_samples
    ]
    final_learned_state_feature_names = _visual_augmented_feature_names(final_train_learned_samples)
    ridge_visual_learned_state = _train_ridge(
        final_train_learned_samples,
        feature_names=final_learned_state_feature_names,
        scenario_names=(),
        alpha=alpha_learned_state,
    )
    if latent_enabled:
        ridge_yolo_latent = _train_ridge(
            final_train_samples,
            feature_names=latent_feature_names,
            scenario_names=(),
            alpha=alpha_yolo_latent,
        )
        final_latent_ood_model = _train_scenario_centroid(
            final_train_samples,
            feature_names=latent_feature_names,
        )
        final_latent_state_feature_names = _latent_state_feature_names(final_train_learned_samples)
        ridge_yolo_latent_state = _train_ridge(
            final_train_learned_samples,
            feature_names=final_latent_state_feature_names,
            scenario_names=(),
            alpha=alpha_yolo_latent_state,
        )
        ridge_hybrid = _train_ridge(
            final_train_samples,
            feature_names=hybrid_feature_names,
            scenario_names=(),
            alpha=alpha_hybrid,
        )
        final_hybrid_state_feature_names = _hybrid_state_feature_names(final_train_learned_samples)
        ridge_hybrid_state = _train_ridge(
            final_train_learned_samples,
            feature_names=final_hybrid_state_feature_names,
            scenario_names=(),
            alpha=alpha_hybrid_state,
        )
    else:
        ridge_yolo_latent = None
        final_latent_ood_model = None
        final_latent_state_feature_names = []
        ridge_yolo_latent_state = None
        ridge_hybrid = None
        final_hybrid_state_feature_names = []
        ridge_hybrid_state = None
    action_visual_unweighted = _train_action_classifier(
        final_train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="uniform",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_visual_oracle_weighted = _train_action_classifier(
        final_train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="oracle_utility",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_visual_regret_weighted = _train_action_classifier(
        final_train_samples,
        feature_names=visual_feature_names,
        scenario_names=(),
        weight_mode="regret_margin",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    action_learned_state_regret_weighted = _train_action_classifier(
        final_train_learned_samples,
        feature_names=final_learned_state_feature_names,
        scenario_names=(),
        weight_mode="regret_margin",
        weight_scale=action_classifier_weight_scale,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
    )
    if latent_enabled:
        action_hybrid_learned_state_regret_weighted = _train_action_classifier(
            final_train_learned_samples,
            feature_names=final_hybrid_state_feature_names,
            scenario_names=(),
            weight_mode="regret_margin",
            weight_scale=action_classifier_weight_scale,
            epochs=action_classifier_epochs,
            lr=action_classifier_lr,
            l2=action_classifier_l2,
        )
    else:
        action_hybrid_learned_state_regret_weighted = None
    tree_visual_no_scenario = _train_tree(
        final_train_samples,
        feature_names=visual_feature_names,
        max_depth=tree_max_depth,
        min_leaf=tree_min_leaf,
        max_splits=tree_max_splits,
    )
    tree_visual_estimated_state = _train_tree(
        final_train_state_samples,
        feature_names=final_estimated_state_feature_names,
        max_depth=tree_max_depth,
        min_leaf=tree_min_leaf,
        max_splits=tree_max_splits,
    )
    global_scores = _mean_utility_by_action(final_train_samples)
    scenario_train_scores = _scenario_mean_utilities(final_train_samples)
    static_policy_ids = (
        "always_none",
        "always_b2_recall",
        "always_b3_tuned",
        "global_mean_utility",
        "scenario_bank_lookup",
        "scenario_train_mean_lookup",
    )
    predictor_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], float]] = {
        "image_ridge_detection_no_scenario": (
            lambda sample: _predict_ridge(ridge_detection_no_scenario, sample),
            min_utility,
        ),
        "image_ridge_detection_no_scenario_calibrated": (
            lambda sample: _predict_ridge(ridge_detection_no_scenario, sample),
            threshold_detection_no_scenario,
        ),
        "image_ridge_visual_no_scenario": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            min_utility,
        ),
        "image_ridge_visual_no_scenario_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            threshold_visual_no_scenario,
        ),
        "image_ridge_visual_estimated_state": (
            lambda sample: _predict_ridge(
                ridge_visual_estimated_state,
                _with_estimated_state(sample, final_state_model),
            ),
            min_utility,
        ),
        "image_ridge_visual_estimated_state_calibrated": (
            lambda sample: _predict_ridge(
                ridge_visual_estimated_state,
                _with_estimated_state(sample, final_state_model),
            ),
            threshold_estimated_state,
        ),
        "image_ridge_visual_learned_state": (
            lambda sample: _predict_ridge(
                ridge_visual_learned_state,
                _with_learned_state(sample, final_learned_model),
            ),
            min_utility,
        ),
        "image_ridge_visual_learned_state_calibrated": (
            lambda sample: _predict_ridge(
                ridge_visual_learned_state,
                _with_learned_state(sample, final_learned_model),
            ),
            threshold_learned_state,
        ),
        "image_ridge_with_scenario": (
            lambda sample: _predict_ridge(ridge_with_scenario, sample),
            min_utility,
        ),
        "image_ridge_with_scenario_calibrated": (
            lambda sample: _predict_ridge(ridge_with_scenario, sample),
            threshold_with_scenario,
        ),
        "image_tree_visual_no_scenario": (
            lambda sample: _predict_tree(tree_visual_no_scenario, sample),
            min_utility,
        ),
        "image_tree_visual_no_scenario_calibrated": (
            lambda sample: _predict_tree(tree_visual_no_scenario, sample),
            threshold_tree_visual,
        ),
        "image_tree_visual_estimated_state": (
            lambda sample: _predict_tree(
                tree_visual_estimated_state,
                _with_estimated_state(sample, final_state_model),
            ),
            min_utility,
        ),
        "image_tree_visual_estimated_state_calibrated": (
            lambda sample: _predict_tree(
                tree_visual_estimated_state,
                _with_estimated_state(sample, final_state_model),
            ),
            threshold_tree_estimated_state,
        ),
    }
    if latent_enabled:
        assert ridge_yolo_latent is not None
        assert ridge_yolo_latent_state is not None
        assert ridge_hybrid is not None
        assert ridge_hybrid_state is not None
        predictor_policies.update(
            {
                "image_ridge_yolo_latent_calibrated": (
                    lambda sample: _predict_ridge(ridge_yolo_latent, sample),
                    threshold_yolo_latent,
                ),
                "image_ridge_yolo_latent_state_calibrated": (
                    lambda sample: _predict_ridge(
                        ridge_yolo_latent_state,
                        _with_learned_state(sample, final_learned_model),
                    ),
                    threshold_yolo_latent_state,
                ),
                "image_ridge_visual_yolo_latent_calibrated": (
                    lambda sample: _predict_ridge(ridge_hybrid, sample),
                    threshold_hybrid,
                ),
                "image_ridge_visual_yolo_latent_state_calibrated": (
                    lambda sample: _predict_ridge(
                        ridge_hybrid_state,
                        _with_learned_state(sample, final_learned_model),
                    ),
                    threshold_hybrid_state,
                ),
            }
        )
    action_threshold_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], Mapping[str, float]]] = {
        "image_ridge_detection_no_scenario_action_calibrated": (
            lambda sample: _predict_ridge(ridge_detection_no_scenario, sample),
            action_thresholds_detection_no_scenario,
        ),
        "image_ridge_visual_no_scenario_action_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            action_thresholds_visual_no_scenario,
        ),
        "image_ridge_visual_estimated_state_action_calibrated": (
            lambda sample: _predict_ridge(
                ridge_visual_estimated_state,
                _with_estimated_state(sample, final_state_model),
            ),
            action_thresholds_estimated_state,
        ),
        "image_ridge_visual_learned_state_action_calibrated": (
            lambda sample: _predict_ridge(
                ridge_visual_learned_state,
                _with_learned_state(sample, final_learned_model),
            ),
            action_thresholds_learned_state,
        ),
        "image_ridge_with_scenario_action_calibrated": (
            lambda sample: _predict_ridge(ridge_with_scenario, sample),
            action_thresholds_with_scenario,
        ),
    }

    def _final_learned_scores(sample: Sample) -> Mapping[str, float]:
        return _predict_ridge(
            ridge_visual_learned_state,
            _with_learned_state(sample, final_learned_model),
        )

    def _final_learned_none_guard(sample: Sample) -> bool:
        return _select_from_scores(
            _final_learned_scores(sample),
            min_utility=threshold_learned_state,
        ) == ACTION_NONE

    threshold_guard_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], bool], float, float]] = {
        "image_ridge_visual_learned_none_guard_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            _final_learned_none_guard,
            threshold_visual_no_scenario,
            learned_none_guard_threshold,
        ),
    }
    scalar_guard_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], float], float, float, float]] = {
        "image_ridge_visual_learned_low_utility_guard_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: -max(_final_learned_scores(sample).values()),
            learned_low_utility_risk_threshold,
            threshold_visual_no_scenario,
            learned_low_utility_guard_threshold,
        ),
        "image_ridge_visual_learned_entropy_guard_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: float(
                _with_learned_state(sample, final_learned_model).features.get("learned_scenario_entropy", 0.0)
            ),
            learned_entropy_risk_threshold,
            threshold_visual_no_scenario,
            learned_entropy_guard_threshold,
        ),
        "image_ridge_visual_ood_distance_guard_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: float(
                _with_estimated_state(sample, final_state_model).features.get("est_scenario_distance_min", 0.0)
            ),
            ood_distance_risk_threshold,
            threshold_visual_no_scenario,
            ood_distance_guard_threshold,
        ),
    }
    b2_scalar_guard_policies: Dict[
        str,
        Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], float], float, float, float | None, str],
    ] = {}
    veto_guard_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], bool], float]] = {
        "image_ridge_visual_learned_none_veto_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            _final_learned_none_guard,
            threshold_visual_no_scenario,
        ),
        "image_ridge_visual_learned_low_utility_veto_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: -max(_final_learned_scores(sample).values()) >= learned_low_utility_veto_risk_threshold,
            threshold_visual_no_scenario,
        ),
        "image_ridge_visual_learned_entropy_veto_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: float(
                _with_learned_state(sample, final_learned_model).features.get("learned_scenario_entropy", 0.0)
            ) >= learned_entropy_veto_risk_threshold,
            threshold_visual_no_scenario,
        ),
        "image_ridge_visual_ood_distance_veto_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            lambda sample: float(
                _with_estimated_state(sample, final_state_model).features.get("est_scenario_distance_min", 0.0)
            ) >= ood_distance_veto_risk_threshold,
            threshold_visual_no_scenario,
        ),
    }
    b2_guard_policies: Dict[
        str,
        Tuple[
            Callable[[Sample], Mapping[str, float]],
            Callable[[Sample], Mapping[str, float]],
            float,
            float,
            float | None,
            str,
        ],
    ] = {
        "image_ridge_visual_b2_learned_none_veto_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            _final_learned_scores,
            threshold_visual_no_scenario,
            b2_learned_none_veto_guard_threshold,
            None,
            "veto",
        ),
        "image_ridge_visual_b2_learned_none_downgrade_calibrated": (
            lambda sample: _predict_ridge(ridge_visual_no_scenario, sample),
            _final_learned_scores,
            threshold_visual_no_scenario,
            b2_learned_none_downgrade_guard_threshold,
            b2_learned_none_downgrade_b3_threshold,
            "downgrade",
        ),
    }
    if latent_enabled:
        assert ridge_yolo_latent is not None
        assert ridge_yolo_latent_state is not None
        assert final_latent_ood_model is not None

        def _final_yolo_latent_state_scores(sample: Sample) -> Mapping[str, float]:
            return _predict_ridge(
                ridge_yolo_latent_state,
                _with_learned_state(sample, final_learned_model),
            )

        def _final_hybrid_state_scores(sample: Sample) -> Mapping[str, float]:
            return _predict_ridge(
                ridge_hybrid_state,
                _with_learned_state(sample, final_learned_model),
            )

        def _final_latent_ood_risk(sample: Sample) -> float:
            return float(
                _estimated_state_features(final_latent_ood_model, sample).get("est_scenario_distance_min", 0.0)
            )

        def _final_blur_risk(sample: Sample) -> float:
            return -float(sample.features.get("img_laplacian_log", 0.0))

        def _final_fog_risk(sample: Sample) -> float:
            return float(sample.features.get("img_haze_proxy", 0.0))

        def _final_hybrid_blur_guard_action(sample: Sample) -> str:
            return _select_from_scores_with_threshold_guard(
                _final_hybrid_state_scores(sample),
                base_threshold=threshold_hybrid_state,
                guard_threshold=hybrid_state_blur_guard_threshold,
                guarded=float(_final_blur_risk(sample)) >= float(hybrid_state_blur_risk_threshold),
            )

        scalar_guard_policies.update(
            {
                "image_ridge_yolo_latent_state_ood_guard_calibrated": (
                    _final_yolo_latent_state_scores,
                    _final_latent_ood_risk,
                    latent_state_ood_risk_threshold,
                    threshold_yolo_latent_state,
                    latent_state_ood_guard_threshold,
                ),
                "image_ridge_yolo_latent_state_blur_guard_calibrated": (
                    _final_yolo_latent_state_scores,
                    _final_blur_risk,
                    latent_state_blur_risk_threshold,
                    threshold_yolo_latent_state,
                    latent_state_blur_guard_threshold,
                ),
                "image_ridge_yolo_latent_state_fog_guard_calibrated": (
                    _final_yolo_latent_state_scores,
                    _final_fog_risk,
                    latent_state_fog_risk_threshold,
                    threshold_yolo_latent_state,
                    latent_state_fog_guard_threshold,
                ),
                "image_ridge_visual_yolo_latent_state_blur_guard_calibrated": (
                    _final_hybrid_state_scores,
                    _final_blur_risk,
                    hybrid_state_blur_risk_threshold,
                    threshold_hybrid_state,
                    hybrid_state_blur_guard_threshold,
                ),
            }
        )
        b2_scalar_guard_policies.update(
            {
                "image_ridge_yolo_latent_b2_ood_downgrade_calibrated": (
                    lambda sample: _predict_ridge(ridge_yolo_latent, sample),
                    _final_latent_ood_risk,
                    b2_latent_ood_risk_threshold,
                    threshold_yolo_latent,
                    b2_latent_ood_downgrade_threshold,
                    "downgrade",
                ),
                "image_ridge_yolo_latent_b2_blur_downgrade_calibrated": (
                    lambda sample: _predict_ridge(ridge_yolo_latent, sample),
                    _final_blur_risk,
                    b2_latent_blur_risk_threshold,
                    threshold_yolo_latent,
                    b2_latent_blur_downgrade_threshold,
                    "downgrade",
                ),
                "image_ridge_yolo_latent_b2_fog_downgrade_calibrated": (
                    lambda sample: _predict_ridge(ridge_yolo_latent, sample),
                    _final_fog_risk,
                    b2_latent_fog_risk_threshold,
                    threshold_yolo_latent,
                    b2_latent_fog_downgrade_threshold,
                    "downgrade",
                ),
            }
        )
        b2_guard_policies["image_ridge_yolo_latent_b2_downgrade_calibrated"] = (
            lambda sample: _predict_ridge(ridge_yolo_latent, sample),
            _final_yolo_latent_state_scores,
            threshold_yolo_latent,
            b2_yolo_latent_downgrade_guard_threshold,
            b2_yolo_latent_downgrade_b3_threshold,
            "downgrade",
        )
        target_light_b2_predict_scores: Callable[[Sample], Mapping[str, float]] = _final_hybrid_state_scores
        target_light_b2_base_policy = "image_ridge_visual_yolo_latent_state_calibrated"
    else:
        target_light_b2_predict_scores = lambda sample: _predict_ridge(ridge_visual_no_scenario, sample)
        target_light_b2_base_policy = "image_ridge_visual_no_scenario_calibrated"
    b2_only_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], float]] = {
        "target_light_b2_vs_none": (
            target_light_b2_predict_scores,
            target_light_b2_threshold,
        ),
    }
    action_classifier_policies: Dict[str, Tuple[Callable[[Sample], Mapping[str, float]], float]] = {
        "image_action_visual_unweighted": (
            lambda sample: _predict_action_classifier(action_visual_unweighted, sample),
            0.0,
        ),
        "image_action_visual_unweighted_calibrated": (
            lambda sample: _predict_action_classifier(action_visual_unweighted, sample),
            action_visual_unweighted_confidence,
        ),
        "image_action_visual_oracle_weighted": (
            lambda sample: _predict_action_classifier(action_visual_oracle_weighted, sample),
            0.0,
        ),
        "image_action_visual_oracle_weighted_calibrated": (
            lambda sample: _predict_action_classifier(action_visual_oracle_weighted, sample),
            action_visual_oracle_confidence,
        ),
        "image_action_visual_regret_weighted": (
            lambda sample: _predict_action_classifier(action_visual_regret_weighted, sample),
            0.0,
        ),
        "image_action_visual_regret_weighted_calibrated": (
            lambda sample: _predict_action_classifier(action_visual_regret_weighted, sample),
            action_visual_regret_confidence,
        ),
        "image_action_learned_state_regret_weighted": (
            lambda sample: _predict_action_classifier(
                action_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            0.0,
        ),
        "image_action_learned_state_regret_weighted_calibrated": (
            lambda sample: _predict_action_classifier(
                action_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            action_learned_regret_confidence,
        ),
    }
    if latent_enabled:
        assert action_hybrid_learned_state_regret_weighted is not None
        action_classifier_policies.update(
            {
                "image_action_visual_yolo_latent_learned_state_regret_weighted": (
                    lambda sample: _predict_action_classifier(
                        action_hybrid_learned_state_regret_weighted,
                        _with_learned_state(sample, final_learned_model),
                    ),
                    0.0,
                ),
                "image_action_visual_yolo_latent_learned_state_regret_weighted_calibrated": (
                    lambda sample: _predict_action_classifier(
                        action_hybrid_learned_state_regret_weighted,
                        _with_learned_state(sample, final_learned_model),
                    ),
                    action_hybrid_learned_regret_confidence,
                ),
            }
        )
    action_probability_scalar_guard_policies: Dict[
        str,
        Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], float], float, float, float],
    ] = {}
    action_probability_scalar_veto_policies: Dict[
        str,
        Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], float], float, float],
    ] = {}
    action_probability_safe_guard_policies: Dict[
        str,
        Tuple[Callable[[Sample], Mapping[str, float]], Callable[[Sample], str], float, str],
    ] = {}
    if latent_enabled:
        assert action_hybrid_learned_state_regret_weighted is not None
        action_probability_scalar_veto_policies[
            "image_action_visual_yolo_latent_learned_state_blur_veto_calibrated"
        ] = (
            lambda sample: _predict_action_classifier(
                action_hybrid_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            _final_blur_risk,
            action_hybrid_blur_veto_risk_threshold,
            action_hybrid_learned_regret_confidence,
        )
        action_probability_scalar_guard_policies[
            "image_action_visual_yolo_latent_learned_state_blur_confidence_guard_calibrated"
        ] = (
            lambda sample: _predict_action_classifier(
                action_hybrid_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            _final_blur_risk,
            action_hybrid_blur_guard_risk_threshold,
            action_hybrid_learned_regret_confidence,
            action_hybrid_blur_guard_confidence,
        )
        action_probability_safe_guard_policies[
            "image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated"
        ] = (
            lambda sample: _predict_action_classifier(
                action_hybrid_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            _final_hybrid_blur_guard_action,
            action_hybrid_learned_regret_confidence,
            "veto",
        )
        action_probability_safe_guard_policies[
            "image_action_visual_yolo_latent_learned_state_b2_safe_ridge_downgrade_calibrated"
        ] = (
            lambda sample: _predict_action_classifier(
                action_hybrid_learned_state_regret_weighted,
                _with_learned_state(sample, final_learned_model),
            ),
            _final_hybrid_blur_guard_action,
            action_hybrid_learned_regret_confidence,
            "b2_downgrade",
        )
    policy_ids_base = (
        *static_policy_ids,
        "image_action_visual_unweighted",
        "image_action_visual_unweighted_calibrated",
        "image_action_visual_oracle_weighted",
        "image_action_visual_oracle_weighted_calibrated",
        "image_action_visual_regret_weighted",
        "image_action_visual_regret_weighted_calibrated",
        "image_action_learned_state_regret_weighted",
        "image_action_learned_state_regret_weighted_calibrated",
        "image_ridge_detection_no_scenario",
        "image_ridge_detection_no_scenario_calibrated",
        "image_ridge_detection_no_scenario_action_calibrated",
        "target_light_b2_vs_none",
        "image_ridge_visual_no_scenario",
        "image_ridge_visual_no_scenario_calibrated",
        "image_ridge_visual_no_scenario_action_calibrated",
        "image_ridge_visual_learned_none_guard_calibrated",
        "image_ridge_visual_learned_low_utility_guard_calibrated",
        "image_ridge_visual_learned_entropy_guard_calibrated",
        "image_ridge_visual_ood_distance_guard_calibrated",
        "image_ridge_visual_learned_none_veto_calibrated",
        "image_ridge_visual_learned_low_utility_veto_calibrated",
        "image_ridge_visual_learned_entropy_veto_calibrated",
        "image_ridge_visual_ood_distance_veto_calibrated",
        "image_ridge_visual_b2_learned_none_veto_calibrated",
        "image_ridge_visual_b2_learned_none_downgrade_calibrated",
        "image_ridge_visual_estimated_state",
        "image_ridge_visual_estimated_state_calibrated",
        "image_ridge_visual_estimated_state_action_calibrated",
        "image_ridge_visual_learned_state",
        "image_ridge_visual_learned_state_calibrated",
        "image_ridge_visual_learned_state_action_calibrated",
        "image_ridge_visual_learned_state_blur_guard",
        "image_ridge_visual_no_scenario_calibrated_blur_guard",
        "image_ridge_with_scenario",
        "image_ridge_with_scenario_calibrated",
        "image_ridge_with_scenario_action_calibrated",
        "image_tree_visual_no_scenario",
        "image_tree_visual_no_scenario_calibrated",
        "image_tree_visual_estimated_state",
        "image_tree_visual_estimated_state_calibrated",
        "oracle_per_image",
    )
    latent_policy_ids = (
        "image_action_visual_yolo_latent_learned_state_regret_weighted",
        "image_action_visual_yolo_latent_learned_state_regret_weighted_calibrated",
        "image_action_visual_yolo_latent_learned_state_blur_veto_calibrated",
        "image_action_visual_yolo_latent_learned_state_blur_confidence_guard_calibrated",
        "image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated",
        "image_action_visual_yolo_latent_learned_state_b2_safe_ridge_downgrade_calibrated",
        "image_ridge_yolo_latent_calibrated",
        "image_ridge_yolo_latent_state_calibrated",
        "image_ridge_yolo_latent_state_ood_guard_calibrated",
        "image_ridge_yolo_latent_state_blur_guard_calibrated",
        "image_ridge_yolo_latent_state_fog_guard_calibrated",
        "image_ridge_yolo_latent_b2_downgrade_calibrated",
        "image_ridge_yolo_latent_b2_ood_downgrade_calibrated",
        "image_ridge_yolo_latent_b2_blur_downgrade_calibrated",
        "image_ridge_yolo_latent_b2_fog_downgrade_calibrated",
        "image_ridge_visual_yolo_latent_calibrated",
        "image_ridge_visual_yolo_latent_state_calibrated",
        "image_ridge_visual_yolo_latent_state_blur_guard_calibrated",
    ) if latent_enabled else ()
    policy_ids = (*policy_ids_base[:-1], *latent_policy_ids, policy_ids_base[-1])

    detail_rows: List[Dict[str, Any]] = []
    test_samples = [sample for sample in samples if sample.split == "test"]
    for sample in test_samples:
        for policy_id in policy_ids:
            if policy_id == "always_none":
                scores = {ACTION_B2: 0.0, ACTION_B3: 0.0}
                selected_action = ACTION_NONE
            elif policy_id == "always_b2_recall":
                scores = {ACTION_B2: 1.0, ACTION_B3: 0.0}
                selected_action = ACTION_B2
            elif policy_id == "always_b3_tuned":
                scores = {ACTION_B2: 0.0, ACTION_B3: 1.0}
                selected_action = ACTION_B3
            elif policy_id == "global_mean_utility":
                scores = dict(global_scores)
                selected_action = _select_from_scores(scores, min_utility=min_utility)
            elif policy_id == "scenario_bank_lookup":
                scores = dict(scenario_bank_scores.get(sample.scenario, global_scores))
                selected_action = _select_from_scores(scores, min_utility=min_utility)
            elif policy_id == "scenario_train_mean_lookup":
                scores = dict(scenario_train_scores.get(sample.scenario, global_scores))
                selected_action = _select_from_scores(scores, min_utility=min_utility)
            elif policy_id == "oracle_per_image":
                scores = dict(sample.utility_by_action)
                selected_action = sample.oracle_action
            elif policy_id == "image_ridge_visual_learned_state_blur_guard":
                scores = dict(_predict_ridge(
                    ridge_visual_learned_state,
                    _with_learned_state(sample, final_learned_model),
                ))
                selected_action = _select_with_blur_guard(
                    scores,
                    sample,
                    min_utility=threshold_learned_state,
                    guard_utility_threshold=blur_guard_utility_threshold,
                    laplacian_log_max=blur_guard_laplacian_log_max,
                    contrast_min=blur_guard_contrast_min,
                    haze_max=blur_guard_haze_max,
                )
            elif policy_id == "image_ridge_visual_no_scenario_calibrated_blur_guard":
                scores = dict(_predict_ridge(ridge_visual_no_scenario, sample))
                selected_action = _select_with_blur_guard(
                    scores,
                    sample,
                    min_utility=threshold_visual_no_scenario,
                    guard_utility_threshold=blur_guard_utility_threshold,
                    laplacian_log_max=blur_guard_laplacian_log_max,
                    contrast_min=blur_guard_contrast_min,
                    haze_max=blur_guard_haze_max,
                )
            elif policy_id in action_threshold_policies:
                predict_scores, thresholds = action_threshold_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = _select_from_scores_per_action(scores, thresholds=thresholds)
            elif policy_id in b2_only_policies:
                predict_scores, threshold = b2_only_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = _select_b2_from_scores(scores, threshold=threshold)
            elif policy_id in threshold_guard_policies:
                predict_scores, is_guarded, base_threshold, guard_threshold = threshold_guard_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = _select_from_scores_with_threshold_guard(
                    scores,
                    base_threshold=base_threshold,
                    guard_threshold=guard_threshold,
                    guarded=is_guarded(sample),
                )
            elif policy_id in scalar_guard_policies:
                predict_scores, risk_score, risk_threshold, base_threshold, guard_threshold = scalar_guard_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = _select_from_scores_with_threshold_guard(
                    scores,
                    base_threshold=base_threshold,
                    guard_threshold=guard_threshold,
                    guarded=float(risk_score(sample)) >= float(risk_threshold),
                )
            elif policy_id in b2_scalar_guard_policies:
                predict_scores, risk_score, risk_threshold, base_threshold, downgrade_threshold, mode = (
                    b2_scalar_guard_policies[policy_id]
                )
                scores = dict(predict_scores(sample))
                selected_action = _select_with_b2_scalar_guard(
                    scores,
                    risk=float(risk_score(sample)),
                    risk_threshold=risk_threshold,
                    base_threshold=base_threshold,
                    downgrade_threshold=downgrade_threshold,
                    mode=mode,
                )
            elif policy_id in veto_guard_policies:
                predict_scores, is_vetoed, threshold = veto_guard_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = ACTION_NONE if is_vetoed(sample) else _select_from_scores(
                    scores,
                    min_utility=threshold,
                )
            elif policy_id in b2_guard_policies:
                (
                    predict_visual_scores,
                    predict_learned_scores,
                    visual_threshold,
                    learned_threshold,
                    downgrade_threshold,
                    mode,
                ) = b2_guard_policies[policy_id]
                scores = dict(predict_visual_scores(sample))
                selected_action = _select_with_b2_action_guard(
                    scores,
                    predict_learned_scores(sample),
                    visual_threshold=visual_threshold,
                    learned_threshold=learned_threshold,
                    downgrade_threshold=downgrade_threshold,
                    mode=mode,
                )
            elif policy_id in action_probability_scalar_veto_policies:
                predict_probabilities, risk_score, risk_threshold, confidence_threshold = (
                    action_probability_scalar_veto_policies[policy_id]
                )
                scores = dict(predict_probabilities(sample))
                selected_action = (
                    ACTION_NONE
                    if float(risk_score(sample)) >= float(risk_threshold)
                    else _select_from_action_probabilities(
                        scores,
                        min_confidence=confidence_threshold,
                    )
                )
            elif policy_id in action_probability_scalar_guard_policies:
                (
                    predict_probabilities,
                    risk_score,
                    risk_threshold,
                    base_confidence,
                    guard_confidence,
                ) = action_probability_scalar_guard_policies[policy_id]
                scores = dict(predict_probabilities(sample))
                selected_action = _select_from_action_probabilities_with_scalar_guard(
                    scores,
                    risk=float(risk_score(sample)),
                    risk_threshold=risk_threshold,
                    base_confidence=base_confidence,
                    guard_confidence=guard_confidence,
                )
            elif policy_id in action_probability_safe_guard_policies:
                predict_probabilities, safe_action, confidence_threshold, mode = (
                    action_probability_safe_guard_policies[policy_id]
                )
                scores = dict(predict_probabilities(sample))
                selected_action = _select_with_action_probability_safe_ridge_guard(
                    scores,
                    safe_action(sample),
                    base_confidence=confidence_threshold,
                    mode=mode,
                )
            elif policy_id in action_classifier_policies:
                predict_probabilities, confidence_threshold = action_classifier_policies[policy_id]
                scores = dict(predict_probabilities(sample))
                selected_action = _select_from_action_probabilities(
                    scores,
                    min_confidence=confidence_threshold,
                )
            else:
                predict_scores, threshold = predictor_policies[policy_id]
                scores = dict(predict_scores(sample))
                selected_action = _select_from_scores(scores, min_utility=threshold)
            detail_rows.append(
                {
                    "policy_id": policy_id,
                    "split": sample.split,
                    "scenario": sample.scenario,
                    "image_name": sample.image_name,
                    "selected_action": selected_action,
                    "oracle_action": sample.oracle_action,
                    "selected_true_utility": sample.utility_by_action.get(selected_action, 0.0),
                    "oracle_utility": sample.oracle_utility,
                    "regret": sample.oracle_utility - sample.utility_by_action.get(selected_action, 0.0),
                    "blur_risk": -float(sample.features.get("img_laplacian_log", 0.0)),
                    "fog_risk": float(sample.features.get("img_haze_proxy", 0.0)),
                    "img_laplacian_log": sample.features.get("img_laplacian_log", ""),
                    "img_contrast_p95_p05": sample.features.get("img_contrast_p95_p05", ""),
                    "img_haze_proxy": sample.features.get("img_haze_proxy", ""),
                    "predicted_none_utility": scores.get(ACTION_NONE, ""),
                    "predicted_b2_utility": scores.get(ACTION_B2, ""),
                    "predicted_b3_utility": scores.get(ACTION_B3, ""),
                    "true_b2_utility": sample.utility_by_action[ACTION_B2],
                    "true_b3_utility": sample.utility_by_action[ACTION_B3],
                }
            )

    summary_rows = _summarize_policy_rows(detail_rows, group_fields=("policy_id",))
    by_degradation_rows = _summarize_policy_rows(detail_rows, group_fields=("policy_id", "scenario"))
    weight_rows = [
        {
            "policy_id": "image_ridge_detection_no_scenario",
            "action_id": "",
            "feature": "__selected_alpha__",
            "weight": alpha_detection_no_scenario,
            "validation_mean_utility": val_score_detection_no_scenario,
        },
        {
            "policy_id": "image_ridge_visual_no_scenario",
            "action_id": "",
            "feature": "__selected_alpha__",
            "weight": alpha_visual_no_scenario,
            "validation_mean_utility": val_score_visual_no_scenario,
        },
        {
            "policy_id": "image_ridge_with_scenario",
            "action_id": "",
            "feature": "__selected_alpha__",
            "weight": alpha_with_scenario,
            "validation_mean_utility": val_score_with_scenario,
        },
        {
            "policy_id": "image_ridge_visual_estimated_state",
            "action_id": "",
            "feature": "__selected_alpha__",
            "weight": alpha_estimated_state,
            "validation_mean_utility": val_score_estimated_state,
        },
        {
            "policy_id": "image_ridge_visual_learned_state",
            "action_id": "",
            "feature": "__selected_alpha__",
            "weight": alpha_learned_state,
            "validation_mean_utility": val_score_learned_state,
        },
        {
            "policy_id": "image_ridge_detection_no_scenario_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_detection_no_scenario,
            "validation_mean_utility": threshold_score_detection,
            "validation_trigger_rate": threshold_trigger_detection,
        },
        {
            "policy_id": "image_ridge_visual_no_scenario_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_visual_no_scenario,
            "validation_mean_utility": threshold_score_visual,
            "validation_trigger_rate": threshold_trigger_visual,
        },
        {
            "policy_id": "image_ridge_visual_estimated_state_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_estimated_state,
            "validation_mean_utility": threshold_score_estimated_state,
            "validation_trigger_rate": threshold_trigger_estimated_state,
        },
        {
            "policy_id": "image_ridge_visual_learned_state_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_learned_state,
            "validation_mean_utility": threshold_score_learned_state,
            "validation_trigger_rate": threshold_trigger_learned_state,
        },
        {
            "policy_id": "blur_guard",
            "action_id": "",
            "feature": "__laplacian_log_max__",
            "weight": blur_guard_laplacian_log_max,
        },
        {
            "policy_id": "blur_guard",
            "action_id": "",
            "feature": "__guard_utility_threshold__",
            "weight": blur_guard_utility_threshold,
        },
        {
            "policy_id": "image_ridge_with_scenario_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_with_scenario,
            "validation_mean_utility": threshold_score_with_scenario,
            "validation_trigger_rate": threshold_trigger_with_scenario,
        },
        {
            "policy_id": "image_tree_visual_no_scenario",
            "action_id": "",
            "feature": "__tree_max_depth__",
            "weight": tree_max_depth,
        },
        {
            "policy_id": "image_tree_visual_no_scenario",
            "action_id": "",
            "feature": "__tree_min_leaf__",
            "weight": tree_min_leaf,
        },
        {
            "policy_id": "image_tree_visual_no_scenario_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_tree_visual,
            "validation_mean_utility": threshold_score_tree_visual,
            "validation_trigger_rate": threshold_trigger_tree_visual,
        },
        {
            "policy_id": "image_tree_visual_estimated_state_calibrated",
            "action_id": "",
            "feature": "__selected_utility_threshold__",
            "weight": threshold_tree_estimated_state,
            "validation_mean_utility": threshold_score_tree_estimated_state,
            "validation_trigger_rate": threshold_trigger_tree_estimated_state,
        },
        {
            "policy_id": "target_light_b2_vs_none",
            "action_id": ACTION_B2,
            "feature": "__selected_b2_threshold__",
            "weight": target_light_b2_threshold,
            "validation_mean_utility": target_light_b2_score,
            "validation_trigger_rate": target_light_b2_trigger,
        },
        {
            "policy_id": "target_light_b2_vs_none",
            "action_id": ACTION_B2,
            "feature": "__base_policy_id__",
            "weight": target_light_b2_base_policy,
        },
    ]
    if latent_enabled:
        weight_rows.extend(
            [
                {
                    "policy_id": "image_ridge_yolo_latent_calibrated",
                    "action_id": "",
                    "feature": "__selected_alpha__",
                    "weight": alpha_yolo_latent,
                    "validation_mean_utility": val_score_yolo_latent,
                },
                {
                    "policy_id": "image_ridge_yolo_latent_calibrated",
                    "action_id": "",
                    "feature": "__selected_utility_threshold__",
                    "weight": threshold_yolo_latent,
                    "validation_mean_utility": threshold_score_yolo_latent,
                    "validation_trigger_rate": threshold_trigger_yolo_latent,
                },
                {
                    "policy_id": "image_ridge_yolo_latent_state_calibrated",
                    "action_id": "",
                    "feature": "__selected_alpha__",
                    "weight": alpha_yolo_latent_state,
                    "validation_mean_utility": val_score_yolo_latent_state,
                },
                {
                    "policy_id": "image_ridge_yolo_latent_state_calibrated",
                    "action_id": "",
                    "feature": "__selected_utility_threshold__",
                    "weight": threshold_yolo_latent_state,
                    "validation_mean_utility": threshold_score_yolo_latent_state,
                    "validation_trigger_rate": threshold_trigger_yolo_latent_state,
                },
                {
                    "policy_id": "image_ridge_visual_yolo_latent_calibrated",
                    "action_id": "",
                    "feature": "__selected_alpha__",
                    "weight": alpha_hybrid,
                    "validation_mean_utility": val_score_hybrid,
                },
                {
                    "policy_id": "image_ridge_visual_yolo_latent_calibrated",
                    "action_id": "",
                    "feature": "__selected_utility_threshold__",
                    "weight": threshold_hybrid,
                    "validation_mean_utility": threshold_score_hybrid,
                    "validation_trigger_rate": threshold_trigger_hybrid,
                },
                {
                    "policy_id": "image_ridge_visual_yolo_latent_state_calibrated",
                    "action_id": "",
                    "feature": "__selected_alpha__",
                    "weight": alpha_hybrid_state,
                    "validation_mean_utility": val_score_hybrid_state,
                },
                {
                    "policy_id": "image_ridge_visual_yolo_latent_state_calibrated",
                    "action_id": "",
                    "feature": "__selected_utility_threshold__",
                    "weight": threshold_hybrid_state,
                    "validation_mean_utility": threshold_score_hybrid_state,
                    "validation_trigger_rate": threshold_trigger_hybrid_state,
                },
            ]
        )
        weight_rows += _b2_guard_weight_rows(
            "image_ridge_yolo_latent_b2_downgrade_calibrated",
            base_threshold=threshold_yolo_latent,
            learned_threshold=b2_yolo_latent_downgrade_guard_threshold,
            downgrade_threshold=b2_yolo_latent_downgrade_b3_threshold,
            mode="downgrade",
            validation_mean_utility=b2_yolo_latent_downgrade_guard_score,
            validation_trigger_rate=b2_yolo_latent_downgrade_guard_trigger,
        )
        weight_rows += _scalar_guard_weight_rows(
            "image_ridge_yolo_latent_state_ood_guard_calibrated",
            risk_threshold=latent_state_ood_risk_threshold,
            guard_threshold=latent_state_ood_guard_threshold,
            base_threshold=threshold_yolo_latent_state,
            validation_mean_utility=latent_state_ood_guard_score,
            validation_trigger_rate=latent_state_ood_guard_trigger,
        )
        weight_rows += _scalar_guard_weight_rows(
            "image_ridge_yolo_latent_state_blur_guard_calibrated",
            risk_threshold=latent_state_blur_risk_threshold,
            guard_threshold=latent_state_blur_guard_threshold,
            base_threshold=threshold_yolo_latent_state,
            validation_mean_utility=latent_state_blur_guard_score,
            validation_trigger_rate=latent_state_blur_guard_trigger,
        )
        weight_rows += _scalar_guard_weight_rows(
            "image_ridge_yolo_latent_state_fog_guard_calibrated",
            risk_threshold=latent_state_fog_risk_threshold,
            guard_threshold=latent_state_fog_guard_threshold,
            base_threshold=threshold_yolo_latent_state,
            validation_mean_utility=latent_state_fog_guard_score,
            validation_trigger_rate=latent_state_fog_guard_trigger,
        )
        weight_rows += _scalar_guard_weight_rows(
            "image_ridge_visual_yolo_latent_state_blur_guard_calibrated",
            risk_threshold=hybrid_state_blur_risk_threshold,
            guard_threshold=hybrid_state_blur_guard_threshold,
            base_threshold=threshold_hybrid_state,
            validation_mean_utility=hybrid_state_blur_guard_score,
            validation_trigger_rate=hybrid_state_blur_guard_trigger,
        )
        weight_rows += _b2_scalar_guard_weight_rows(
            "image_ridge_yolo_latent_b2_ood_downgrade_calibrated",
            risk_threshold=b2_latent_ood_risk_threshold,
            base_threshold=threshold_yolo_latent,
            downgrade_threshold=b2_latent_ood_downgrade_threshold,
            mode="downgrade",
            validation_mean_utility=b2_latent_ood_downgrade_score,
            validation_trigger_rate=b2_latent_ood_downgrade_trigger,
        )
        weight_rows += _b2_scalar_guard_weight_rows(
            "image_ridge_yolo_latent_b2_blur_downgrade_calibrated",
            risk_threshold=b2_latent_blur_risk_threshold,
            base_threshold=threshold_yolo_latent,
            downgrade_threshold=b2_latent_blur_downgrade_threshold,
            mode="downgrade",
            validation_mean_utility=b2_latent_blur_downgrade_score,
            validation_trigger_rate=b2_latent_blur_downgrade_trigger,
        )
        weight_rows += _b2_scalar_guard_weight_rows(
            "image_ridge_yolo_latent_b2_fog_downgrade_calibrated",
            risk_threshold=b2_latent_fog_risk_threshold,
            base_threshold=threshold_yolo_latent,
            downgrade_threshold=b2_latent_fog_downgrade_threshold,
            mode="downgrade",
            validation_mean_utility=b2_latent_fog_downgrade_score,
            validation_trigger_rate=b2_latent_fog_downgrade_trigger,
        )
    weight_rows += _action_threshold_weight_rows(
        "image_ridge_detection_no_scenario_action_calibrated",
        action_thresholds_detection_no_scenario,
        validation_mean_utility=action_threshold_score_detection,
        validation_trigger_rate=action_threshold_trigger_detection,
    )
    weight_rows += _action_threshold_weight_rows(
        "image_ridge_visual_no_scenario_action_calibrated",
        action_thresholds_visual_no_scenario,
        validation_mean_utility=action_threshold_score_visual,
        validation_trigger_rate=action_threshold_trigger_visual,
    )
    weight_rows += _action_threshold_weight_rows(
        "image_ridge_visual_estimated_state_action_calibrated",
        action_thresholds_estimated_state,
        validation_mean_utility=action_threshold_score_estimated_state,
        validation_trigger_rate=action_threshold_trigger_estimated_state,
    )
    weight_rows += _action_threshold_weight_rows(
        "image_ridge_visual_learned_state_action_calibrated",
        action_thresholds_learned_state,
        validation_mean_utility=action_threshold_score_learned_state,
        validation_trigger_rate=action_threshold_trigger_learned_state,
    )
    weight_rows += _action_threshold_weight_rows(
        "image_ridge_with_scenario_action_calibrated",
        action_thresholds_with_scenario,
        validation_mean_utility=action_threshold_score_with_scenario,
        validation_trigger_rate=action_threshold_trigger_with_scenario,
    )
    weight_rows += _threshold_guard_weight_rows(
        "image_ridge_visual_learned_none_guard_calibrated",
        guard_threshold=learned_none_guard_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_none_guard_score,
        validation_trigger_rate=learned_none_guard_trigger,
    )
    weight_rows += _scalar_guard_weight_rows(
        "image_ridge_visual_learned_low_utility_guard_calibrated",
        risk_threshold=learned_low_utility_risk_threshold,
        guard_threshold=learned_low_utility_guard_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_low_utility_guard_score,
        validation_trigger_rate=learned_low_utility_guard_trigger,
    )
    weight_rows += _scalar_guard_weight_rows(
        "image_ridge_visual_learned_entropy_guard_calibrated",
        risk_threshold=learned_entropy_risk_threshold,
        guard_threshold=learned_entropy_guard_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_entropy_guard_score,
        validation_trigger_rate=learned_entropy_guard_trigger,
    )
    weight_rows += _scalar_guard_weight_rows(
        "image_ridge_visual_ood_distance_guard_calibrated",
        risk_threshold=ood_distance_risk_threshold,
        guard_threshold=ood_distance_guard_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=ood_distance_guard_score,
        validation_trigger_rate=ood_distance_guard_trigger,
    )
    weight_rows += _veto_guard_weight_rows(
        "image_ridge_visual_learned_none_veto_calibrated",
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_none_veto_score,
        validation_trigger_rate=learned_none_veto_trigger,
    )
    weight_rows += _b2_guard_weight_rows(
        "image_ridge_visual_b2_learned_none_veto_calibrated",
        base_threshold=threshold_visual_no_scenario,
        learned_threshold=b2_learned_none_veto_guard_threshold,
        mode="veto",
        validation_mean_utility=b2_learned_none_veto_guard_score,
        validation_trigger_rate=b2_learned_none_veto_guard_trigger,
    )
    weight_rows += _b2_guard_weight_rows(
        "image_ridge_visual_b2_learned_none_downgrade_calibrated",
        base_threshold=threshold_visual_no_scenario,
        learned_threshold=b2_learned_none_downgrade_guard_threshold,
        downgrade_threshold=b2_learned_none_downgrade_b3_threshold,
        mode="downgrade",
        validation_mean_utility=b2_learned_none_downgrade_guard_score,
        validation_trigger_rate=b2_learned_none_downgrade_guard_trigger,
    )
    weight_rows += _scalar_veto_guard_weight_rows(
        "image_ridge_visual_learned_low_utility_veto_calibrated",
        risk_threshold=learned_low_utility_veto_risk_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_low_utility_veto_score,
        validation_trigger_rate=learned_low_utility_veto_trigger,
    )
    weight_rows += _scalar_veto_guard_weight_rows(
        "image_ridge_visual_learned_entropy_veto_calibrated",
        risk_threshold=learned_entropy_veto_risk_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=learned_entropy_veto_score,
        validation_trigger_rate=learned_entropy_veto_trigger,
    )
    weight_rows += _scalar_veto_guard_weight_rows(
        "image_ridge_visual_ood_distance_veto_calibrated",
        risk_threshold=ood_distance_veto_risk_threshold,
        base_threshold=threshold_visual_no_scenario,
        validation_mean_utility=ood_distance_veto_score,
        validation_trigger_rate=ood_distance_veto_trigger,
    )
    weight_rows += _action_classifier_diagnostic_rows(
        "image_action_visual_unweighted_calibrated",
        weight_mode="uniform",
        confidence_threshold=action_visual_unweighted_confidence,
        validation_mean_utility=action_visual_unweighted_score,
        validation_trigger_rate=action_visual_unweighted_trigger,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
        weight_scale=action_classifier_weight_scale,
    )
    weight_rows += _action_classifier_diagnostic_rows(
        "image_action_visual_oracle_weighted_calibrated",
        weight_mode="oracle_utility",
        confidence_threshold=action_visual_oracle_confidence,
        validation_mean_utility=action_visual_oracle_score,
        validation_trigger_rate=action_visual_oracle_trigger,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
        weight_scale=action_classifier_weight_scale,
    )
    weight_rows += _action_classifier_diagnostic_rows(
        "image_action_visual_regret_weighted_calibrated",
        weight_mode="regret_margin",
        confidence_threshold=action_visual_regret_confidence,
        validation_mean_utility=action_visual_regret_score,
        validation_trigger_rate=action_visual_regret_trigger,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
        weight_scale=action_classifier_weight_scale,
    )
    weight_rows += _action_classifier_diagnostic_rows(
        "image_action_learned_state_regret_weighted_calibrated",
        weight_mode="regret_margin",
        confidence_threshold=action_learned_regret_confidence,
        validation_mean_utility=action_learned_regret_score,
        validation_trigger_rate=action_learned_regret_trigger,
        epochs=action_classifier_epochs,
        lr=action_classifier_lr,
        l2=action_classifier_l2,
        weight_scale=action_classifier_weight_scale,
    )
    if latent_enabled:
        weight_rows += _action_classifier_diagnostic_rows(
            "image_action_visual_yolo_latent_learned_state_regret_weighted_calibrated",
            weight_mode="regret_margin",
            confidence_threshold=action_hybrid_learned_regret_confidence,
            validation_mean_utility=action_hybrid_learned_regret_score,
            validation_trigger_rate=action_hybrid_learned_regret_trigger,
            epochs=action_classifier_epochs,
            lr=action_classifier_lr,
            l2=action_classifier_l2,
            weight_scale=action_classifier_weight_scale,
        )
        weight_rows += _action_probability_scalar_veto_weight_rows(
            "image_action_visual_yolo_latent_learned_state_blur_veto_calibrated",
            confidence_threshold=action_hybrid_learned_regret_confidence,
            risk_threshold=action_hybrid_blur_veto_risk_threshold,
            validation_mean_utility=action_hybrid_blur_veto_score,
            validation_trigger_rate=action_hybrid_blur_veto_trigger,
        )
        weight_rows += _action_probability_scalar_guard_weight_rows(
            "image_action_visual_yolo_latent_learned_state_blur_confidence_guard_calibrated",
            base_confidence=action_hybrid_learned_regret_confidence,
            guard_confidence=action_hybrid_blur_guard_confidence,
            risk_threshold=action_hybrid_blur_guard_risk_threshold,
            validation_mean_utility=action_hybrid_blur_guard_score,
            validation_trigger_rate=action_hybrid_blur_guard_trigger,
        )
        weight_rows += _action_probability_safe_guard_weight_rows(
            "image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated",
            confidence_threshold=action_hybrid_learned_regret_confidence,
            safe_policy_id="image_ridge_visual_yolo_latent_state_blur_guard_calibrated",
            mode="veto",
            validation_mean_utility=action_hybrid_safe_ridge_veto_score,
            validation_trigger_rate=action_hybrid_safe_ridge_veto_trigger,
        )
        weight_rows += _action_probability_safe_guard_weight_rows(
            "image_action_visual_yolo_latent_learned_state_b2_safe_ridge_downgrade_calibrated",
            confidence_threshold=action_hybrid_learned_regret_confidence,
            safe_policy_id="image_ridge_visual_yolo_latent_state_blur_guard_calibrated",
            mode="b2_downgrade",
            validation_mean_utility=action_hybrid_b2_safe_ridge_downgrade_score,
            validation_trigger_rate=action_hybrid_b2_safe_ridge_downgrade_trigger,
        )
    weight_rows += _model_weight_rows(
        "image_ridge_detection_no_scenario",
        ridge_detection_no_scenario,
    )
    weight_rows += _model_weight_rows(
        "image_ridge_visual_no_scenario",
        ridge_visual_no_scenario,
    )
    weight_rows += _model_weight_rows(
        "image_ridge_visual_estimated_state",
        ridge_visual_estimated_state,
    )
    weight_rows += _model_weight_rows(
        "image_ridge_visual_learned_state",
        ridge_visual_learned_state,
    )
    weight_rows += _model_weight_rows(
        "image_ridge_with_scenario",
        ridge_with_scenario,
    )
    if latent_enabled:
        assert ridge_yolo_latent is not None
        assert ridge_yolo_latent_state is not None
        assert ridge_hybrid is not None
        assert ridge_hybrid_state is not None
        weight_rows += _model_weight_rows(
            "image_ridge_yolo_latent_calibrated",
            ridge_yolo_latent,
        )
        weight_rows += _model_weight_rows(
            "image_ridge_yolo_latent_state_calibrated",
            ridge_yolo_latent_state,
        )
        weight_rows += _model_weight_rows(
            "image_ridge_visual_yolo_latent_calibrated",
            ridge_hybrid,
        )
        weight_rows += _model_weight_rows(
            "image_ridge_visual_yolo_latent_state_calibrated",
            ridge_hybrid_state,
        )
    return detail_rows, summary_rows, by_degradation_rows, weight_rows


def _summarize_policy_rows(rows: Sequence[Mapping[str, Any]], *, group_fields: Sequence[str]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row[field]) for field in group_fields)].append(row)
    out: List[Dict[str, Any]] = []
    for key, group_rows in sorted(grouped.items()):
        total = len(group_rows)
        selected_counts = Counter(str(row["selected_action"]) for row in group_rows)
        oracle_counts = Counter(str(row["oracle_action"]) for row in group_rows)
        total_utility = sum(float(row["selected_true_utility"]) for row in group_rows)
        oracle_utility = sum(float(row["oracle_utility"]) for row in group_rows)
        action_accuracy = sum(
            1 for row in group_rows if str(row["selected_action"]) == str(row["oracle_action"])
        ) / float(total)
        trigger_count = sum(1 for row in group_rows if str(row["selected_action"]) != ACTION_NONE)
        oracle_trigger_count = sum(1 for row in group_rows if str(row["oracle_action"]) != ACTION_NONE)
        row_out: Dict[str, Any] = {
            group_fields[idx]: key[idx]
            for idx in range(len(group_fields))
        }
        row_out.update(
            {
                "n_samples": total,
                "total_true_utility": total_utility,
                "mean_true_utility": total_utility / float(total) if total else 0.0,
                "oracle_total_utility": oracle_utility,
                "oracle_mean_utility": oracle_utility / float(total) if total else 0.0,
                "oracle_capture_rate": total_utility / oracle_utility if oracle_utility > 1e-12 else 0.0,
                "mean_regret": (oracle_utility - total_utility) / float(total) if total else 0.0,
                "action_accuracy": action_accuracy,
                "trigger_count": trigger_count,
                "trigger_rate": trigger_count / float(total) if total else 0.0,
                "predictor_trigger_count": trigger_count,
                "predictor_trigger_rate": trigger_count / float(total) if total else 0.0,
                "oracle_trigger_count": oracle_trigger_count,
                "oracle_trigger_rate": oracle_trigger_count / float(total) if total else 0.0,
                "selected_b2_count": selected_counts[ACTION_B2],
                "selected_b3_count": selected_counts[ACTION_B3],
                "selected_none_count": selected_counts[ACTION_NONE],
                "oracle_b2_count": oracle_counts[ACTION_B2],
                "oracle_b3_count": oracle_counts[ACTION_B3],
                "oracle_none_count": oracle_counts[ACTION_NONE],
            }
        )
        out.append(row_out)
    return out


def _action_confusion_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    counts: Counter[Tuple[str, str, str]] = Counter()
    for row in rows:
        policy_id = str(row.get("policy_id", ""))
        selected_action = str(row.get("selected_action", ACTION_NONE))
        oracle_action = str(row.get("oracle_action", ACTION_NONE))
        grouped[policy_id].append(row)
        counts[(policy_id, oracle_action, selected_action)] += 1

    out: List[Dict[str, Any]] = []
    for policy_id in sorted(grouped):
        total = float(len(grouped[policy_id]))
        for oracle_action in ACTION_CLASSES:
            oracle_total = sum(
                counts[(policy_id, oracle_action, selected_action)]
                for selected_action in ACTION_CLASSES
            )
            for selected_action in ACTION_CLASSES:
                count = counts[(policy_id, oracle_action, selected_action)]
                out.append(
                    {
                        "policy_id": policy_id,
                        "oracle_action": oracle_action,
                        "selected_action": selected_action,
                        "count": count,
                        "fraction_of_policy": count / total if total else 0.0,
                        "fraction_within_oracle_action": (
                            count / float(oracle_total) if oracle_total else 0.0
                        ),
                    }
                )
    return out


def _false_trigger_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        if str(row.get("selected_action", ACTION_NONE)) == ACTION_NONE:
            continue
        if float(row.get("selected_true_utility", 0.0)) > 0.0:
            continue
        out.append(dict(row))
    return out


def _summarize_false_triggers(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return []
    group_fields = ["policy_id", "scenario"]
    if any("heldout_scenario" in row for row in rows):
        group_fields.insert(1, "heldout_scenario")
    grouped: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = defaultdict(list)
    false_grouped: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in group_fields)
        grouped[key].append(row)
        if str(row.get("selected_action", ACTION_NONE)) != ACTION_NONE and float(row.get("selected_true_utility", 0.0)) <= 0.0:
            false_grouped[key].append(row)

    out: List[Dict[str, Any]] = []
    for key, group_rows in sorted(grouped.items()):
        false_rows = false_grouped.get(key, [])
        trigger_count = sum(1 for row in group_rows if str(row.get("selected_action", ACTION_NONE)) != ACTION_NONE)
        false_count = len(false_rows)
        row_out = {field: key[idx] for idx, field in enumerate(group_fields)}
        row_out.update(
            {
                "n_samples": len(group_rows),
                "trigger_count": trigger_count,
                "false_trigger_count": false_count,
                "false_trigger_rate": false_count / float(len(group_rows)) if group_rows else 0.0,
                "false_trigger_per_trigger_rate": false_count / float(trigger_count) if trigger_count else 0.0,
                "mean_false_trigger_utility": (
                    sum(float(row.get("selected_true_utility", 0.0)) for row in false_rows) / float(false_count)
                    if false_count
                    else 0.0
                ),
                "b2_false_trigger_count": sum(1 for row in false_rows if str(row.get("selected_action")) == ACTION_B2),
                "b3_false_trigger_count": sum(1 for row in false_rows if str(row.get("selected_action")) == ACTION_B3),
            }
        )
        out.append(row_out)
    return out


def _model_weight_rows(policy_id: str, model: RidgeModel) -> List[Dict[str, Any]]:
    feature_names = list(model.feature_names) + [f"scenario={name}" for name in model.scenario_names] + ["intercept"]
    rows: List[Dict[str, Any]] = []
    for action, weights in sorted(model.weights_by_action.items()):
        for feature, weight in zip(feature_names, weights):
            rows.append(
                {
                    "policy_id": policy_id,
                    "action_id": action,
                    "feature": feature,
                    "weight": float(weight),
                }
            )
    return rows


def _action_threshold_weight_rows(
    policy_id: str,
    thresholds: Mapping[str, float],
    *,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    return [
        {
            "policy_id": policy_id,
            "action_id": action,
            "feature": "__selected_utility_threshold__",
            "weight": float(thresholds.get(action, 0.0)),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        }
        for action in TARGET_ACTIONS
    ]


def _threshold_guard_weight_rows(
    policy_id: str,
    *,
    guard_threshold: float,
    base_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    return [
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__base_utility_threshold__",
            "weight": float(base_threshold),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        },
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__guard_utility_threshold__",
            "weight": float(guard_threshold),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        },
    ]


def _scalar_guard_weight_rows(
    policy_id: str,
    *,
    risk_threshold: float,
    guard_threshold: float,
    base_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    rows = _threshold_guard_weight_rows(
        policy_id,
        guard_threshold=guard_threshold,
        base_threshold=base_threshold,
        validation_mean_utility=validation_mean_utility,
        validation_trigger_rate=validation_trigger_rate,
    )
    rows.append(
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__guard_risk_threshold__",
            "weight": float(risk_threshold),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        }
    )
    return rows


def _veto_guard_weight_rows(
    policy_id: str,
    *,
    base_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    return [
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__base_utility_threshold__",
            "weight": float(base_threshold),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        },
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__veto_guard__",
            "weight": 1.0,
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        },
    ]


def _b2_guard_weight_rows(
    policy_id: str,
    *,
    base_threshold: float,
    learned_threshold: float,
    downgrade_threshold: float | None = None,
    mode: str,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__base_utility_threshold__",
            "weight": float(base_threshold),
        },
        {
            **common,
            "feature": "__learned_utility_threshold__",
            "weight": float(learned_threshold),
        },
        {
            **common,
            "feature": "__downgrade_utility_threshold__",
            "weight": "" if downgrade_threshold is None else float(downgrade_threshold),
        },
        {
            **common,
            "feature": "__b2_guard_mode__",
            "weight": mode,
        },
    ]


def _scalar_veto_guard_weight_rows(
    policy_id: str,
    *,
    risk_threshold: float,
    base_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    rows = _veto_guard_weight_rows(
        policy_id,
        base_threshold=base_threshold,
        validation_mean_utility=validation_mean_utility,
        validation_trigger_rate=validation_trigger_rate,
    )
    rows.append(
        {
            "policy_id": policy_id,
            "action_id": "",
            "feature": "__veto_risk_threshold__",
            "weight": float(risk_threshold),
            "validation_mean_utility": validation_mean_utility,
            "validation_trigger_rate": validation_trigger_rate,
        }
    )
    return rows


def _b2_scalar_guard_weight_rows(
    policy_id: str,
    *,
    risk_threshold: float,
    base_threshold: float,
    downgrade_threshold: float | None,
    mode: str,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__base_utility_threshold__",
            "weight": float(base_threshold),
        },
        {
            **common,
            "feature": "__guard_risk_threshold__",
            "weight": float(risk_threshold),
        },
        {
            **common,
            "feature": "__downgrade_utility_threshold__",
            "weight": "" if downgrade_threshold is None else float(downgrade_threshold),
        },
        {
            **common,
            "feature": "__b2_guard_mode__",
            "weight": mode,
        },
    ]


def _action_classifier_diagnostic_rows(
    policy_id: str,
    *,
    weight_mode: str,
    confidence_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
    epochs: int,
    lr: float,
    l2: float,
    weight_scale: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__selected_action_confidence_threshold__",
            "weight": float(confidence_threshold),
        },
        {
            **common,
            "feature": "__action_classifier_weight_mode__",
            "weight": weight_mode,
        },
        {
            **common,
            "feature": "__action_classifier_weight_scale__",
            "weight": float(weight_scale),
        },
        {
            **common,
            "feature": "__action_classifier_epochs__",
            "weight": int(epochs),
        },
        {
            **common,
            "feature": "__action_classifier_lr__",
            "weight": float(lr),
        },
        {
            **common,
            "feature": "__action_classifier_l2__",
            "weight": float(l2),
        },
    ]


def _action_probability_scalar_veto_weight_rows(
    policy_id: str,
    *,
    confidence_threshold: float,
    risk_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__selected_action_confidence_threshold__",
            "weight": float(confidence_threshold),
        },
        {
            **common,
            "feature": "__veto_risk_threshold__",
            "weight": float(risk_threshold),
        },
        {
            **common,
            "feature": "__veto_guard__",
            "weight": 1.0,
        },
    ]


def _action_probability_scalar_guard_weight_rows(
    policy_id: str,
    *,
    base_confidence: float,
    guard_confidence: float,
    risk_threshold: float,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__base_action_confidence_threshold__",
            "weight": float(base_confidence),
        },
        {
            **common,
            "feature": "__guard_action_confidence_threshold__",
            "weight": float(guard_confidence),
        },
        {
            **common,
            "feature": "__guard_risk_threshold__",
            "weight": float(risk_threshold),
        },
    ]


def _action_probability_safe_guard_weight_rows(
    policy_id: str,
    *,
    confidence_threshold: float,
    safe_policy_id: str,
    mode: str,
    validation_mean_utility: float,
    validation_trigger_rate: float,
) -> List[Dict[str, Any]]:
    common = {
        "policy_id": policy_id,
        "action_id": "",
        "validation_mean_utility": validation_mean_utility,
        "validation_trigger_rate": validation_trigger_rate,
    }
    return [
        {
            **common,
            "feature": "__selected_action_confidence_threshold__",
            "weight": float(confidence_threshold),
        },
        {
            **common,
            "feature": "__safe_policy_id__",
            "weight": safe_policy_id,
        },
        {
            **common,
            "feature": "__safe_guard_mode__",
            "weight": mode,
        },
    ]


def _ridge_policy_mean_utility(
    *,
    train_samples: Sequence[Sample],
    eval_samples: Sequence[Sample],
    feature_names: Sequence[str],
    scenario_names: Sequence[str],
    alpha: float,
    min_utility: float,
) -> float:
    model = _train_ridge(
        train_samples,
        feature_names=feature_names,
        scenario_names=scenario_names,
        alpha=alpha,
    )
    total = 0.0
    for sample in eval_samples:
        selected_action = _select_from_scores(
            _predict_ridge(model, sample),
            min_utility=min_utility,
        )
        total += sample.utility_by_action.get(selected_action, 0.0)
    return total / float(len(eval_samples)) if eval_samples else float("-inf")


def _select_alpha(
    *,
    train_samples: Sequence[Sample],
    validation_samples: Sequence[Sample],
    feature_names: Sequence[str],
    scenario_names: Sequence[str],
    alpha_grid: Sequence[float],
    fallback_alpha: float,
    min_utility: float,
) -> tuple[float, float]:
    if not validation_samples or not alpha_grid:
        return fallback_alpha, float("nan")
    best_alpha = float(alpha_grid[0])
    best_score = float("-inf")
    for alpha in alpha_grid:
        score = _ridge_policy_mean_utility(
            train_samples=train_samples,
            eval_samples=validation_samples,
            feature_names=feature_names,
            scenario_names=scenario_names,
            alpha=float(alpha),
            min_utility=min_utility,
        )
        if score > best_score:
            best_alpha = float(alpha)
            best_score = score
    return best_alpha, best_score


def _sample_rows(samples: Sequence[Sample]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sample in samples:
        row: Dict[str, Any] = {
            "split": sample.split,
            "scenario": sample.scenario,
            "image_name": sample.image_name,
            "oracle_action": sample.oracle_action,
            "oracle_utility": sample.oracle_utility,
            **sample.label_fields,
            **sample.features,
        }
        rows.append(row)
    return rows


def _stringify(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    return [
        {key: _fmt(value) for key, value in row.items()}
        for row in rows
    ]


def _replace_split(sample: Sample, split: str) -> Sample:
    return Sample(
        scenario=sample.scenario,
        image_name=sample.image_name,
        split=split,
        features=sample.features,
        utility_by_action=sample.utility_by_action,
        oracle_action=sample.oracle_action,
        oracle_utility=sample.oracle_utility,
        label_fields=sample.label_fields,
    )


def _evaluate_leave_one_scenario_out(
    samples: Sequence[Sample],
    *,
    scenario_bank_scores: Mapping[str, Mapping[str, float]],
    min_utility: float,
    ridge_alpha: float,
    ridge_alpha_grid: Sequence[float],
    latent_ridge_alpha_grid: Sequence[float],
    utility_threshold_grid: Sequence[float],
    tree_max_depth: int,
    tree_min_leaf: int,
    tree_max_splits: int,
    learned_state_epochs: int,
    learned_state_lr: float,
    learned_state_l2: float,
    action_classifier_epochs: int,
    action_classifier_lr: float,
    action_classifier_l2: float,
    action_classifier_weight_scale: float,
    action_confidence_threshold_grid: Sequence[float],
    blur_guard_laplacian_log_max: float,
    blur_guard_contrast_min: float,
    blur_guard_haze_max: float,
    blur_guard_utility_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_detail_rows: List[Dict[str, Any]] = []
    all_model_rows: List[Dict[str, Any]] = []
    for heldout_scenario in _scenario_names(samples):
        fold_samples: List[Sample] = []
        for sample in samples:
            if sample.scenario == heldout_scenario:
                split = "test"
            elif sample.split == "validation":
                split = "validation"
            else:
                split = "train"
            fold_samples.append(_replace_split(sample, split))

        fold_train_samples = [sample for sample in fold_samples if sample.split == "train"]
        fold_validation_samples = [sample for sample in fold_samples if sample.split == "validation"]
        if not fold_train_samples or not fold_validation_samples:
            raise RuntimeError(f"LOSO fold has empty train/validation partition: {heldout_scenario}")

        fold_detail_rows, _, _, fold_model_rows = _evaluate_policies(
            fold_samples,
            train_samples=fold_train_samples,
            validation_samples=fold_validation_samples,
            scenario_bank_scores=scenario_bank_scores,
            min_utility=min_utility,
            ridge_alpha=ridge_alpha,
            ridge_alpha_grid=ridge_alpha_grid,
            latent_ridge_alpha_grid=latent_ridge_alpha_grid,
            utility_threshold_grid=utility_threshold_grid,
            tree_max_depth=tree_max_depth,
            tree_min_leaf=tree_min_leaf,
            tree_max_splits=tree_max_splits,
            learned_state_epochs=learned_state_epochs,
            learned_state_lr=learned_state_lr,
            learned_state_l2=learned_state_l2,
            action_classifier_epochs=action_classifier_epochs,
            action_classifier_lr=action_classifier_lr,
            action_classifier_l2=action_classifier_l2,
            action_classifier_weight_scale=action_classifier_weight_scale,
            action_confidence_threshold_grid=action_confidence_threshold_grid,
            blur_guard_laplacian_log_max=blur_guard_laplacian_log_max,
            blur_guard_contrast_min=blur_guard_contrast_min,
            blur_guard_haze_max=blur_guard_haze_max,
            blur_guard_utility_threshold=blur_guard_utility_threshold,
        )
        for row in fold_detail_rows:
            enriched = dict(row)
            enriched["heldout_scenario"] = heldout_scenario
            all_detail_rows.append(enriched)
        for row in fold_model_rows:
            enriched = dict(row)
            enriched["heldout_scenario"] = heldout_scenario
            all_model_rows.append(enriched)

    summary_rows = _summarize_policy_rows(all_detail_rows, group_fields=("policy_id",))
    by_heldout_rows = _summarize_policy_rows(
        all_detail_rows,
        group_fields=("policy_id", "heldout_scenario"),
    )
    return all_detail_rows, summary_rows, by_heldout_rows, all_model_rows


def _row_by_policy(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    return {str(row["policy_id"]): row for row in rows}


def _write_grouped_bar_svg(
    path: Path,
    *,
    title: str,
    labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[float], str]],
    y_label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width = 980
    height = 520
    left = 92
    right = 32
    top = 72
    bottom = 120
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max([0.01] + [value for _, values, _ in series for value in values])
    y_max = max_val * 1.18
    group_w = plot_w / max(1, len(labels))
    bar_w = min(34.0, group_w / max(1, len(series) + 1))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#111827">{title}</text>',
        f'<text x="22" y="{top + plot_h / 2}" transform="rotate(-90 22 {top + plot_h / 2})" font-family="Arial, sans-serif" font-size="13" fill="#374151">{y_label}</text>',
    ]
    for idx in range(6):
        value = y_max * idx / 5.0
        y = top + plot_h - (value / y_max) * plot_h
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#6b7280">{value:.2f}</text>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827" stroke-width="1.2"/>')
    for group_idx, label in enumerate(labels):
        center = left + group_w * (group_idx + 0.5)
        parts.append(f'<text x="{center:.2f}" y="{height - 78}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#374151">{label}</text>')
        for series_idx, (_, values, color) in enumerate(series):
            x = center - (len(series) * bar_w) / 2.0 + series_idx * bar_w
            h = (float(values[group_idx]) / y_max) * plot_h
            y = top + plot_h - h
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w - 3:.2f}" height="{h:.2f}" fill="{color}"/>')
            parts.append(f'<text x="{x + (bar_w - 3) / 2:.2f}" y="{y - 5:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#111827">{float(values[group_idx]):.3f}</text>')
    legend_x = left
    legend_y = height - 42
    for name, _, color in series:
        parts.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="13" height="13" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 18}" y="{legend_y}" font-family="Arial, sans-serif" font-size="12" fill="#374151">{name}</text>')
        legend_x += 220
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_paper_plots(
    output_dir: Path,
    *,
    summary_rows: Sequence[Mapping[str, Any]],
    loso_summary_rows: Sequence[Mapping[str, Any]],
    loso_by_heldout_rows: Sequence[Mapping[str, Any]] = (),
) -> None:
    if not loso_summary_rows:
        return
    random_by_policy = _row_by_policy(summary_rows)
    loso_by_policy = _row_by_policy(loso_summary_rows)
    policies = [
        "scenario_bank_lookup",
        "image_ridge_visual_no_scenario_calibrated",
        "image_ridge_visual_learned_state_calibrated",
        "image_ridge_visual_learned_state_blur_guard",
        "image_ridge_with_scenario",
    ]
    labels = [
        "Scenario bank",
        "Visual calibrated",
        "Learned state",
        "Learned + guard",
        "Scenario-aware",
    ]
    capture_random = [
        _safe_float(random_by_policy.get(policy, {}).get("oracle_capture_rate"))
        for policy in policies
    ]
    capture_loso = [
        _safe_float(loso_by_policy.get(policy, {}).get("oracle_capture_rate"))
        for policy in policies
    ]
    trigger_random = [
        _safe_float(random_by_policy.get(policy, {}).get("trigger_rate"))
        for policy in policies
    ]
    trigger_loso = [
        _safe_float(loso_by_policy.get(policy, {}).get("trigger_rate"))
        for policy in policies
    ]
    plot_dir = output_dir / "paper_plots"
    _write_grouped_bar_svg(
        plot_dir / "policy_capture_random_vs_loso.svg",
        title="Oracle Capture: Random Split vs LOSO",
        labels=labels,
        series=(
            ("Random split", capture_random, "#2563eb"),
            ("LOSO", capture_loso, "#f97316"),
        ),
        y_label="Oracle capture rate",
    )
    _write_grouped_bar_svg(
        plot_dir / "policy_trigger_random_vs_loso.svg",
        title="Trigger Rate: Random Split vs LOSO",
        labels=labels,
        series=(
            ("Random split", trigger_random, "#2563eb"),
            ("LOSO", trigger_loso, "#f97316"),
        ),
        y_label="Trigger rate",
    )
    if loso_by_heldout_rows:
        selected = {
            (str(row["policy_id"]), str(row["heldout_scenario"])): row
            for row in loso_by_heldout_rows
        }
        scenarios = sorted({str(row["heldout_scenario"]) for row in loso_by_heldout_rows})
        _write_grouped_bar_svg(
            plot_dir / "loso_capture_by_heldout_scenario.svg",
            title="LOSO Oracle Capture by Held-Out Scenario",
            labels=scenarios,
            series=(
                (
                    "Scenario bank",
                    [
                        _safe_float(selected.get(("scenario_bank_lookup", scenario), {}).get("oracle_capture_rate"))
                        for scenario in scenarios
                    ],
                    "#6b7280",
                ),
                (
                    "Visual calibrated",
                    [
                        _safe_float(selected.get(("image_ridge_visual_no_scenario_calibrated", scenario), {}).get("oracle_capture_rate"))
                        for scenario in scenarios
                    ],
                    "#2563eb",
                ),
                (
                    "Learned + guard",
                    [
                        _safe_float(selected.get(("image_ridge_visual_learned_state_blur_guard", scenario), {}).get("oracle_capture_rate"))
                        for scenario in scenarios
                    ],
                    "#16a34a",
                ),
            ),
            y_label="Oracle capture rate",
        )


def _dataset_args(
    args: argparse.Namespace,
    *,
    backend_root: Path,
    scenarios: Sequence[str],
    gt_yolo_dir: Path,
    gt_split: str,
    gt_category_id: int,
    pred_class_id: int,
    pred_class_ids: Sequence[int] | None,
    latent_cache_csv: Path | None,
) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(
        {
            "backend_root": backend_root,
            "scenario": list(scenarios),
            "gt_yolo_dir": gt_yolo_dir,
            "gt_split": gt_split,
            "gt_category_id": gt_category_id,
            "pred_class_id": pred_class_id,
            "pred_class_ids": list(pred_class_ids) if pred_class_ids is not None else None,
            "latent_cache_csv": latent_cache_csv,
        }
    )
    return argparse.Namespace(**values)


def _write_policy_bundle(
    out: Path,
    *,
    prefix: str,
    detail_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    by_degradation_rows: Sequence[Mapping[str, Any]],
    weight_rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(out / f"{prefix}_policy_selection_detail.csv", _stringify(detail_rows))
    _write_csv(out / f"{prefix}_policy_summary.csv", _stringify(summary_rows))
    _write_csv(out / f"{prefix}_policy_by_degradation.csv", _stringify(by_degradation_rows))
    _write_csv(out / f"{prefix}_false_trigger_detail.csv", _stringify(_false_trigger_rows(detail_rows)))
    _write_csv(out / f"{prefix}_false_trigger_summary.csv", _stringify(_summarize_false_triggers(detail_rows)))
    _write_csv(out / f"{prefix}_action_confusion.csv", _stringify(_action_confusion_rows(detail_rows)))
    _write_csv(out / f"{prefix}_ridge_feature_weights.csv", _stringify(weight_rows))


def _run_transfer_mode(args: argparse.Namespace) -> None:
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_latent_cache = (
        args.latent_cache_csv.expanduser().resolve()
        if args.latent_cache_csv is not None
        else out / "transfer_source_yolo_latent_features.csv"
    )
    target_latent_cache = (
        args.transfer_target_latent_cache_csv.expanduser().resolve()
        if args.transfer_target_latent_cache_csv is not None
        else out / "transfer_target_yolo_latent_features.csv"
    )
    source_args = _dataset_args(
        args,
        backend_root=args.backend_root.expanduser().resolve(),
        scenarios=args.scenario,
        gt_yolo_dir=args.gt_yolo_dir.expanduser().resolve(),
        gt_split=args.gt_split,
        gt_category_id=args.gt_category_id,
        pred_class_id=args.pred_class_id,
        pred_class_ids=args.pred_class_ids,
        latent_cache_csv=source_latent_cache if args.enable_yolo_latent_features else None,
    )
    target_args = _dataset_args(
        args,
        backend_root=args.transfer_target_backend_root.expanduser().resolve(),
        scenarios=args.transfer_target_scenario,
        gt_yolo_dir=args.transfer_target_gt_yolo_dir.expanduser().resolve(),
        gt_split=args.transfer_target_gt_split,
        gt_category_id=args.transfer_target_gt_category_id,
        pred_class_id=args.transfer_target_pred_class_id,
        pred_class_ids=args.transfer_target_pred_class_ids,
        latent_cache_csv=target_latent_cache if args.enable_yolo_latent_features else None,
    )

    source_samples = _assign_train_validation(
        _build_samples(source_args),
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    target_samples_raw = _build_samples(target_args)
    if not source_samples or not target_samples_raw:
        raise RuntimeError("Transfer mode produced empty source or target samples.")
    source_train = [sample for sample in source_samples if sample.split == "train"]
    source_validation = [sample for sample in source_samples if sample.split == "validation"]
    if not source_train or not source_validation:
        raise RuntimeError("Transfer source split produced an empty train or validation partition.")

    scenario_bank_scores = _load_scenario_bank_scores(source_args)
    zero_target_samples = _assign_transfer_target_splits(
        target_samples_raw,
        calibration_fraction=0.0,
        seed=args.seed,
    )
    zero_detail, zero_summary, zero_by_degradation, zero_weights = _evaluate_policies(
        list(source_train) + list(source_validation) + list(zero_target_samples),
        train_samples=source_train,
        validation_samples=source_validation,
        scenario_bank_scores=scenario_bank_scores,
        min_utility=args.min_utility,
        ridge_alpha=args.ridge_alpha,
        ridge_alpha_grid=args.ridge_alpha_grid,
        latent_ridge_alpha_grid=args.latent_ridge_alpha_grid,
        utility_threshold_grid=args.utility_threshold_grid,
        tree_max_depth=args.tree_max_depth,
        tree_min_leaf=args.tree_min_leaf,
        tree_max_splits=args.tree_max_splits,
        learned_state_epochs=args.learned_state_epochs,
        learned_state_lr=args.learned_state_lr,
        learned_state_l2=args.learned_state_l2,
        action_classifier_epochs=args.action_classifier_epochs,
        action_classifier_lr=args.action_classifier_lr,
        action_classifier_l2=args.action_classifier_l2,
        action_classifier_weight_scale=args.action_classifier_weight_scale,
        action_confidence_threshold_grid=args.action_confidence_threshold_grid,
        blur_guard_laplacian_log_max=args.blur_guard_laplacian_log_max,
        blur_guard_contrast_min=args.blur_guard_contrast_min,
        blur_guard_haze_max=args.blur_guard_haze_max,
        blur_guard_utility_threshold=args.blur_guard_utility_threshold,
    )
    _write_policy_bundle(
        out,
        prefix="transfer_zero_shot",
        detail_rows=zero_detail,
        summary_rows=zero_summary,
        by_degradation_rows=zero_by_degradation,
        weight_rows=zero_weights,
    )

    calibrated_summary: List[Dict[str, Any]] = []
    if args.transfer_target_calibration_fraction > 0.0:
        target_split = _assign_transfer_target_splits(
            target_samples_raw,
            calibration_fraction=args.transfer_target_calibration_fraction,
            seed=args.seed + 1,
        )
        target_validation = [sample for sample in target_split if sample.split == "validation"]
        target_test = [sample for sample in target_split if sample.split == "test"]
        if not target_validation or not target_test:
            raise RuntimeError("Transfer target calibration split produced empty validation or test samples.")
        calibrated_detail, calibrated_summary, calibrated_by_degradation, calibrated_weights = _evaluate_policies(
            list(source_train) + list(target_validation) + list(target_test),
            train_samples=source_train,
            validation_samples=target_validation,
            final_refit_samples=list(source_train) + list(source_validation),
            scenario_bank_scores=scenario_bank_scores,
            min_utility=args.min_utility,
            ridge_alpha=args.ridge_alpha,
            ridge_alpha_grid=args.ridge_alpha_grid,
            latent_ridge_alpha_grid=args.latent_ridge_alpha_grid,
            utility_threshold_grid=args.utility_threshold_grid,
            tree_max_depth=args.tree_max_depth,
            tree_min_leaf=args.tree_min_leaf,
            tree_max_splits=args.tree_max_splits,
            learned_state_epochs=args.learned_state_epochs,
            learned_state_lr=args.learned_state_lr,
            learned_state_l2=args.learned_state_l2,
            action_classifier_epochs=args.action_classifier_epochs,
            action_classifier_lr=args.action_classifier_lr,
            action_classifier_l2=args.action_classifier_l2,
            action_classifier_weight_scale=args.action_classifier_weight_scale,
            action_confidence_threshold_grid=args.action_confidence_threshold_grid,
            blur_guard_laplacian_log_max=args.blur_guard_laplacian_log_max,
            blur_guard_contrast_min=args.blur_guard_contrast_min,
            blur_guard_haze_max=args.blur_guard_haze_max,
            blur_guard_utility_threshold=args.blur_guard_utility_threshold,
        )
        _write_policy_bundle(
            out,
            prefix="transfer_target_calibrated",
            detail_rows=calibrated_detail,
            summary_rows=calibrated_summary,
            by_degradation_rows=calibrated_by_degradation,
            weight_rows=calibrated_weights,
        )

    _write_csv(out / "transfer_source_samples.csv", _stringify(_sample_rows(source_samples)))
    _write_csv(out / "transfer_target_samples.csv", _stringify(_sample_rows(zero_target_samples)))
    config = {
        "mode": "source_to_target_transfer",
        "source_backend_root": str(source_args.backend_root),
        "source_scenarios": list(source_args.scenario),
        "source_gt_yolo_dir": str(source_args.gt_yolo_dir),
        "source_gt_category_id": source_args.gt_category_id,
        "source_pred_class_ids": sorted(_resolve_pred_class_ids(source_args)),
        "target_backend_root": str(target_args.backend_root),
        "target_scenarios": list(target_args.scenario),
        "target_gt_yolo_dir": str(target_args.gt_yolo_dir),
        "target_gt_category_id": target_args.gt_category_id,
        "target_pred_class_ids": sorted(_resolve_pred_class_ids(target_args)),
        "precision_penalty_weight": args.precision_penalty_weight,
        "lambda_latency": args.lambda_latency,
        "lambda_payload": args.lambda_payload,
        "min_utility": args.min_utility,
        "source_train_count": len(source_train),
        "source_validation_count": len(source_validation),
        "target_sample_count": len(zero_target_samples),
        "target_calibration_fraction": args.transfer_target_calibration_fraction,
        "enable_yolo_latent_features": args.enable_yolo_latent_features,
        "source_latent_cache_csv": str(source_latent_cache) if args.enable_yolo_latent_features else "",
        "target_latent_cache_csv": str(target_latent_cache) if args.enable_yolo_latent_features else "",
    }
    (out / "transfer_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 96)
    print("source->target transfer evaluation")
    print(f"source_train={len(source_train)} source_validation={len(source_validation)} target_test={len(zero_target_samples)}")
    print(f"saved: {out}")
    print("-" * 96)
    for row in zero_summary:
        print(
            f"zero_shot {row['policy_id']}: mean_utility={row['mean_true_utility']:.6f} "
            f"capture={row['oracle_capture_rate']:.6f} accuracy={row['action_accuracy']:.6f} "
            f"trigger_rate={row['trigger_rate']:.6f}"
        )
    if calibrated_summary:
        print("-" * 96)
        for row in calibrated_summary:
            print(
                f"target_calibrated {row['policy_id']}: mean_utility={row['mean_true_utility']:.6f} "
                f"capture={row['oracle_capture_rate']:.6f} accuracy={row['action_accuracy']:.6f} "
                f"trigger_rate={row['trigger_rate']:.6f}"
            )
    print("=" * 96)


def main() -> None:
    args = _parse_args()
    if args.transfer_target_backend_root is not None:
        _run_transfer_mode(args)
        return

    samples = _assign_splits(
        _build_samples(args),
        test_fraction=args.test_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    if not samples:
        raise RuntimeError("No image-level samples were built.")
    train_samples = [sample for sample in samples if sample.split == "train"]
    validation_samples = [sample for sample in samples if sample.split == "validation"]
    test_samples = [sample for sample in samples if sample.split == "test"]
    if not train_samples or not test_samples:
        raise RuntimeError("Train/test split produced an empty partition.")

    scenario_bank_scores = _load_scenario_bank_scores(args)
    detail_rows, summary_rows, by_degradation_rows, weight_rows = _evaluate_policies(
        samples,
        train_samples=train_samples,
        validation_samples=validation_samples,
        scenario_bank_scores=scenario_bank_scores,
        min_utility=args.min_utility,
        ridge_alpha=args.ridge_alpha,
        ridge_alpha_grid=args.ridge_alpha_grid,
        latent_ridge_alpha_grid=args.latent_ridge_alpha_grid,
        utility_threshold_grid=args.utility_threshold_grid,
        tree_max_depth=args.tree_max_depth,
        tree_min_leaf=args.tree_min_leaf,
        tree_max_splits=args.tree_max_splits,
        learned_state_epochs=args.learned_state_epochs,
        learned_state_lr=args.learned_state_lr,
        learned_state_l2=args.learned_state_l2,
        action_classifier_epochs=args.action_classifier_epochs,
        action_classifier_lr=args.action_classifier_lr,
        action_classifier_l2=args.action_classifier_l2,
        action_classifier_weight_scale=args.action_classifier_weight_scale,
        action_confidence_threshold_grid=args.action_confidence_threshold_grid,
        blur_guard_laplacian_log_max=args.blur_guard_laplacian_log_max,
        blur_guard_contrast_min=args.blur_guard_contrast_min,
        blur_guard_haze_max=args.blur_guard_haze_max,
        blur_guard_utility_threshold=args.blur_guard_utility_threshold,
    )

    out = args.output_dir.expanduser().resolve()
    _write_csv(out / "image_level_samples.csv", _stringify(_sample_rows(samples)))
    _write_csv(out / "policy_selection_detail.csv", _stringify(detail_rows))
    _write_csv(out / "policy_summary.csv", _stringify(summary_rows))
    _write_csv(out / "policy_by_degradation.csv", _stringify(by_degradation_rows))
    _write_csv(out / "false_trigger_detail.csv", _stringify(_false_trigger_rows(detail_rows)))
    _write_csv(out / "false_trigger_summary.csv", _stringify(_summarize_false_triggers(detail_rows)))
    _write_csv(out / "action_confusion.csv", _stringify(_action_confusion_rows(detail_rows)))
    _write_csv(out / "ridge_feature_weights.csv", _stringify(weight_rows))

    loso_summary_rows: List[Dict[str, Any]] = []
    loso_by_heldout_rows: List[Dict[str, Any]] = []
    if args.run_leave_one_scenario_out:
        loso_detail_rows, loso_summary_rows, loso_by_heldout_rows, loso_model_rows = (
            _evaluate_leave_one_scenario_out(
                samples,
                scenario_bank_scores=scenario_bank_scores,
                min_utility=args.min_utility,
                ridge_alpha=args.ridge_alpha,
                ridge_alpha_grid=args.ridge_alpha_grid,
                latent_ridge_alpha_grid=args.latent_ridge_alpha_grid,
                utility_threshold_grid=args.utility_threshold_grid,
                tree_max_depth=args.tree_max_depth,
                tree_min_leaf=args.tree_min_leaf,
                tree_max_splits=args.tree_max_splits,
                learned_state_epochs=args.learned_state_epochs,
                learned_state_lr=args.learned_state_lr,
                learned_state_l2=args.learned_state_l2,
                action_classifier_epochs=args.action_classifier_epochs,
                action_classifier_lr=args.action_classifier_lr,
                action_classifier_l2=args.action_classifier_l2,
                action_classifier_weight_scale=args.action_classifier_weight_scale,
                action_confidence_threshold_grid=args.action_confidence_threshold_grid,
                blur_guard_laplacian_log_max=args.blur_guard_laplacian_log_max,
                blur_guard_contrast_min=args.blur_guard_contrast_min,
                blur_guard_haze_max=args.blur_guard_haze_max,
                blur_guard_utility_threshold=args.blur_guard_utility_threshold,
            )
        )
        _write_csv(out / "loso_policy_selection_detail.csv", _stringify(loso_detail_rows))
        _write_csv(out / "loso_policy_summary.csv", _stringify(loso_summary_rows))
        _write_csv(out / "loso_policy_by_heldout_scenario.csv", _stringify(loso_by_heldout_rows))
        _write_csv(out / "loso_false_trigger_detail.csv", _stringify(_false_trigger_rows(loso_detail_rows)))
        _write_csv(out / "loso_false_trigger_summary.csv", _stringify(_summarize_false_triggers(loso_detail_rows)))
        _write_csv(out / "loso_action_confusion.csv", _stringify(_action_confusion_rows(loso_detail_rows)))
        _write_csv(out / "loso_model_diagnostics.csv", _stringify(loso_model_rows))
    _write_paper_plots(
        out,
        summary_rows=summary_rows,
        loso_summary_rows=loso_summary_rows,
        loso_by_heldout_rows=loso_by_heldout_rows,
    )

    config = {
        "backend_root": str(args.backend_root),
        "scenario_delta_csv": str(
            args.scenario_delta_csv
            if args.scenario_delta_csv is not None
            else args.backend_root / "_analysis" / "delta_vs_b0.csv"
        ),
        "scenarios": list(args.scenario),
        "gt_yolo_dir": str(args.gt_yolo_dir),
        "gt_split": args.gt_split,
        "gt_category_id": args.gt_category_id,
        "pred_class_id": args.pred_class_id,
        "pred_class_ids": sorted(_resolve_pred_class_ids(args)),
        "precision_penalty_weight": args.precision_penalty_weight,
        "lambda_latency": args.lambda_latency,
        "lambda_payload": args.lambda_payload,
        "min_utility": args.min_utility,
        "test_fraction": args.test_fraction,
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "ridge_alpha": args.ridge_alpha,
        "ridge_alpha_grid": list(args.ridge_alpha_grid),
        "latent_ridge_alpha_grid": list(args.latent_ridge_alpha_grid),
        "utility_threshold_grid": list(args.utility_threshold_grid),
        "tree_max_depth": args.tree_max_depth,
        "tree_min_leaf": args.tree_min_leaf,
        "tree_max_splits": args.tree_max_splits,
        "learned_state_epochs": args.learned_state_epochs,
        "learned_state_lr": args.learned_state_lr,
        "learned_state_l2": args.learned_state_l2,
        "action_classifier_epochs": args.action_classifier_epochs,
        "action_classifier_lr": args.action_classifier_lr,
        "action_classifier_l2": args.action_classifier_l2,
        "action_classifier_weight_scale": args.action_classifier_weight_scale,
        "action_confidence_threshold_grid": list(args.action_confidence_threshold_grid),
        "blur_guard_laplacian_log_max": args.blur_guard_laplacian_log_max,
        "blur_guard_contrast_min": args.blur_guard_contrast_min,
        "blur_guard_haze_max": args.blur_guard_haze_max,
        "blur_guard_utility_threshold": args.blur_guard_utility_threshold,
        "run_leave_one_scenario_out": args.run_leave_one_scenario_out,
        "score_thres": args.score_thres,
        "iou_thres": args.iou_thres,
        "small_area_ratio": args.small_area_ratio,
        "large_area_ratio": args.large_area_ratio,
        "max_images_per_scenario": args.max_images_per_scenario,
        "enable_yolo_latent_features": args.enable_yolo_latent_features,
        "latent_weights": str(args.latent_weights),
        "latent_device": args.latent_device,
        "latent_layers": list(args.latent_layers),
        "latent_cache_csv": str(_latent_cache_path(args)) if args.enable_yolo_latent_features else "",
        "sample_count": len(samples),
        "train_count": len(train_samples),
        "validation_count": len(validation_samples),
        "test_count": len(test_samples),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("=" * 96)
    print(
        f"samples={len(samples)} train={len(train_samples)} "
        f"validation={len(validation_samples)} test={len(test_samples)}"
    )
    print(f"saved: {out}")
    print("-" * 96)
    for row in summary_rows:
        print(
            f"{row['policy_id']}: mean_utility={row['mean_true_utility']:.6f} "
            f"capture={row['oracle_capture_rate']:.6f} accuracy={row['action_accuracy']:.6f} "
            f"trigger_rate={row['trigger_rate']:.6f}"
        )
    if loso_summary_rows:
        print("-" * 96)
        print("leave-one-scenario-out:")
        for row in loso_summary_rows:
            print(
                f"{row['policy_id']}: mean_utility={row['mean_true_utility']:.6f} "
                f"capture={row['oracle_capture_rate']:.6f} accuracy={row['action_accuracy']:.6f} "
                f"trigger_rate={row['trigger_rate']:.6f}"
            )
    print("=" * 96)


if __name__ == "__main__":
    main()
