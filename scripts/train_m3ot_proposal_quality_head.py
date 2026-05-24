#!/usr/bin/env python3
"""Train source1-only proposal-quality probes from track-confirmed labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from detection.yolo_reid import (  # noqa: E402
    FrozenYoloLayerExtractor,
    GeMPool,
    build_reid_head,
    feature_roi_xyxy,
    gem_p_value,
    list_images,
    set_seed,
    write_csv,
)
from scripts.run_m3ot_gt_track_state_probe import _auc, _sigmoid, _train_logistic  # noqa: E402


SCALAR_FEATURES = (
    "score",
    "area_frac",
    "aspect",
    "edge_distance_norm",
    "proposal_count_frame",
    "b0_count_frame",
    "gt_count_frame",
    "is_high_conf",
    "is_low_conf_promotion_like",
    "overlaps_b0",
)

TEMPORAL_FEATURES = (
    "track_age",
    "visibility_count_w3",
    "visibility_count_w5",
    "score_mean_w3",
    "score_mean_w5",
    "score_std_w3",
    "score_std_w5",
    "box_iou_prev",
    "center_shift_norm",
    "area_delta_rel",
    "aspect_delta_rel",
    "gap_since_last_match",
    "proposal_density_frame",
)


@dataclass(frozen=True)
class FrameBlock:
    name: str
    start: int
    end: int


@dataclass(frozen=True)
class ModelResult:
    feature_set: str
    probs: np.ndarray
    selected_threshold: float
    selection_rule: str
    feature_names: tuple[str, ...]


class GemQualityHead(nn.Module):
    def __init__(self, *, in_channels: int) -> None:
        super().__init__()
        self.pool = GeMPool()
        self.classifier = nn.Linear(int(in_channels), 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pool(x)
        logits = self.classifier(pooled)
        emb = F.normalize(pooled, dim=1)
        return emb, logits


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M3OT source1 proposal-quality probe heads.")
    parser.add_argument("--label-csv", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", type=str, default="exp_20260524_004_track_confirmed_proposal_quality_head")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--persistence-window", type=int, default=3)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--roi-size", type=int, default=8)
    parser.add_argument("--min-roi-size", type=int, default=1)
    parser.add_argument("--feature-sets", nargs="+", default=["score_only", "scalar", "roi_meanmax", "roi_scalar"])
    parser.add_argument("--elastic-net-l1", type=float, default=0.0)
    parser.add_argument("--temporal-track-iou", type=float, default=0.30)
    parser.add_argument("--temporal-track-max-gap", type=int, default=5)
    parser.add_argument("--temporal-center-dist-diag-factor", type=float, default=0.0)
    parser.add_argument("--quality-variants", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--part-k", type=int, default=4)
    parser.add_argument("--train-frames", type=int, nargs=2, default=[1, 200])
    parser.add_argument("--threshold-blocks", type=int, nargs="+", default=[201, 250, 251, 300])
    parser.add_argument("--validation-block", type=int, nargs=2, default=[301, 400])
    parser.add_argument("--test-blocks", type=int, nargs="+", default=[401, 500, 501, 600])
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--retention-guard", type=float, default=0.85)
    parser.add_argument("--negative-reject-guard", type=float, default=0.30)
    parser.add_argument("--kept-precision-guard", type=float, default=0.86)
    parser.add_argument("--score-improvement-guard", type=float, default=0.10)
    parser.add_argument("--high-conf-fp-stress-guard", type=float, default=0.50)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--quality-lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _parse_box(value: object) -> tuple[float, float, float, float]:
    parts = [float(item) for item in str(value).split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected xyxy box, got {value!r}")
    return parts[0], parts[1], parts[2], parts[3]


def _box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_aspect(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) / max(max(0.0, y2 - y1), 1.0e-6)


def _edge_distance_norm(box: Sequence[float], *, img_w: int, img_h: int) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    margin = min(x1, y1, float(img_w) - x2, float(img_h) - y2)
    return max(0.0, margin) / max(min(float(img_w), float(img_h)), 1.0)


def _parse_blocks(values: Sequence[int], *, prefix: str) -> List[FrameBlock]:
    if len(values) % 2 != 0:
        raise ValueError(f"{prefix} blocks must contain START END pairs")
    blocks: List[FrameBlock] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        blocks.append(FrameBlock(name=f"{prefix}_{start}_{end}", start=start, end=end))
    return blocks


def _threshold_grid(min_value: float, max_value: float, step: float) -> List[float]:
    if float(step) <= 0.0:
        raise ValueError("threshold step must be positive")
    values: List[float] = []
    current = float(min_value)
    while current <= float(max_value) + 1.0e-9:
        values.append(round(current, 6))
        current += float(step)
    return values


def _frame_mask(frame_ids: np.ndarray, block: FrameBlock) -> np.ndarray:
    return (frame_ids >= int(block.start)) & (frame_ids <= int(block.end))


def load_labeled_samples(
    path: Path,
    *,
    frame_start: int,
    frame_end: int,
    match_iou: float,
    persistence_window: int,
    img_w: int,
    img_h: int,
) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows:
        required = {"frame_id", "proposal_index", "score", "box_xyxy", "match_iou", "persistence_window", "oracle_label"}
        missing = sorted(required - set(rows[0]))
        if missing:
            raise RuntimeError(f"{path} missing required columns: {missing}")
    out: List[Dict[str, object]] = []
    for row in rows:
        frame_id = _safe_int(row.get("frame_id"))
        if frame_id < int(frame_start) or frame_id > int(frame_end):
            continue
        if abs(_safe_float(row.get("match_iou")) - float(match_iou)) > 1.0e-6:
            continue
        if _safe_int(row.get("persistence_window")) != int(persistence_window):
            continue
        label_name = str(row.get("oracle_label", ""))
        if label_name == "positive":
            label = 1
            is_binary = 1
        elif label_name == "negative":
            label = 0
            is_binary = 1
        else:
            label = -1
            is_binary = 0
        box = _parse_box(row["box_xyxy"])
        area = _box_area(box)
        item: Dict[str, object] = {
            **row,
            "frame_id": frame_id,
            "proposal_index": _safe_int(row.get("proposal_index")),
            "score": _safe_float(row.get("score")),
            "label": label,
            "is_binary": is_binary,
            "area_frac": area / max(float(img_w * img_h), 1.0),
            "aspect": _box_aspect(box),
            "edge_distance_norm": _edge_distance_norm(box, img_w=img_w, img_h=img_h),
            "box_tuple": box,
            "proposal_count_frame": _safe_float(row.get("proposal_count_frame")),
            "b0_count_frame": _safe_float(row.get("b0_count_frame")),
            "gt_count_frame": _safe_float(row.get("gt_count_frame")),
            "is_high_conf": _safe_float(row.get("is_high_conf")),
            "is_low_conf_promotion_like": _safe_float(row.get("is_low_conf_promotion_like")),
            "overlaps_b0": _safe_float(row.get("overlaps_b0")),
        }
        out.append(item)
    out.sort(key=lambda item: (_safe_int(item.get("frame_id")), _safe_int(item.get("proposal_index"))))
    return out


def _matrix_from_rows(rows: Sequence[Mapping[str, object]], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray([[_safe_float(row.get(name)) for name in feature_names] for row in rows], dtype=np.float32)


def _rel_delta(current: float, previous: float) -> float:
    return (float(current) - float(previous)) / max(abs(float(previous)), 1.0e-6)


def _box_center_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a]
    bx1, by1, bx2, by2 = [float(value) for value in b]
    return math.hypot(0.5 * (ax1 + ax2) - 0.5 * (bx1 + bx2), 0.5 * (ay1 + ay2) - 0.5 * (by1 + by2))


def _box_diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def _iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a]
    bx1, by1, bx2, by2 = [float(value) for value in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _track_window(history: Sequence[Mapping[str, object]], *, frame_id: int, window: int) -> List[Mapping[str, object]]:
    start = int(frame_id) - int(window) + 1
    return [item for item in history if _safe_int(item.get("frame_id")) >= start]


def add_temporal_proposal_features(
    rows: Sequence[Mapping[str, object]],
    *,
    iou_thres: float,
    max_gap: int,
    center_dist_diag_factor: float,
) -> List[Dict[str, object]]:
    """Add past-only pseudo-tracklet features to source1 proposal rows.

    The matching state is built from proposal boxes/scores only. GT labels and
    future frames are deliberately not used, so the features are suitable for a
    deployable pre-support proposal-quality gate.
    """

    out = [dict(row) for row in rows]
    tracks: List[Dict[str, object]] = []
    next_track_id = 1
    for row in sorted(out, key=lambda item: (_safe_int(item.get("frame_id")), _safe_int(item.get("proposal_index")))):
        frame_id = _safe_int(row.get("frame_id"))
        box = row["box_tuple"]  # type: ignore[assignment]
        score = _safe_float(row.get("score"))
        area = _box_area(box)  # type: ignore[arg-type]
        aspect = _box_aspect(box)  # type: ignore[arg-type]
        best_track: Dict[str, object] | None = None
        best_score = -1.0
        best_iou = 0.0
        for track in tracks:
            gap = frame_id - _safe_int(track.get("last_frame_id"))
            if gap <= 0 or gap > int(max_gap):
                continue
            last_box = track["last_box"]  # type: ignore[index]
            iou = _iou_xyxy(box, last_box)  # type: ignore[arg-type]
            center_ok = False
            if float(center_dist_diag_factor) > 0.0:
                max_dist = float(center_dist_diag_factor) * max(_box_diag(box), _box_diag(last_box), 1.0)  # type: ignore[arg-type]
                center_ok = _box_center_distance(box, last_box) <= max_dist  # type: ignore[arg-type]
            if iou >= float(iou_thres) or center_ok:
                match_score = iou if iou >= float(iou_thres) else 1.0e-6
                if match_score > best_score:
                    best_track = track
                    best_score = float(match_score)
                    best_iou = float(iou)

        if best_track is None:
            track = {
                "track_id": next_track_id,
                "last_frame_id": frame_id,
                "last_box": box,
                "history": [],
            }
            tracks.append(track)
            next_track_id += 1
            prev_box = box
            prev_score = score
            prev_area = area
            prev_aspect = aspect
            gap = int(max_gap) + 1
            iou_prev = 0.0
        else:
            track = best_track
            history = track["history"]  # type: ignore[index]
            previous = history[-1] if history else {}
            prev_box = track["last_box"]  # type: ignore[index]
            prev_score = _safe_float(previous.get("score"), score)
            prev_area = _safe_float(previous.get("area"), area)
            prev_aspect = _safe_float(previous.get("aspect"), aspect)
            gap = frame_id - _safe_int(track.get("last_frame_id"))
            iou_prev = best_iou

        history = track["history"]  # type: ignore[index]
        history.append({"frame_id": frame_id, "box": box, "score": score, "area": area, "aspect": aspect})
        track["last_frame_id"] = frame_id
        track["last_box"] = box

        window3 = _track_window(history, frame_id=frame_id, window=3)
        window5 = _track_window(history, frame_id=frame_id, window=5)
        scores3 = np.asarray([_safe_float(item.get("score")) for item in window3], dtype=np.float32)
        scores5 = np.asarray([_safe_float(item.get("score")) for item in window5], dtype=np.float32)
        row["track_id"] = int(track["track_id"])
        row["track_age"] = int(len(history))
        row["visibility_count_w3"] = int(len(window3))
        row["visibility_count_w5"] = int(len(window5))
        row["score_mean_w3"] = float(scores3.mean()) if len(scores3) else score
        row["score_mean_w5"] = float(scores5.mean()) if len(scores5) else score
        row["score_std_w3"] = float(scores3.std()) if len(scores3) else 0.0
        row["score_std_w5"] = float(scores5.std()) if len(scores5) else 0.0
        row["box_iou_prev"] = float(iou_prev)
        row["center_shift_norm"] = _box_center_distance(box, prev_box) / max(_box_diag(prev_box), 1.0)  # type: ignore[arg-type]
        row["area_delta_rel"] = _rel_delta(area, prev_area)
        row["aspect_delta_rel"] = _rel_delta(aspect, prev_aspect)
        row["gap_since_last_match"] = int(gap)
        row["proposal_density_frame"] = _safe_float(row.get("proposal_count_frame"))
    return out


def _labels(rows: Sequence[Mapping[str, object]]) -> np.ndarray:
    return np.asarray([_safe_float(row.get("label"), -1.0) for row in rows], dtype=np.float32)


def _binary_mask(rows: Sequence[Mapping[str, object]]) -> np.ndarray:
    return np.asarray([_safe_int(row.get("is_binary")) == 1 for row in rows], dtype=bool)


def extract_roi_meanmax_features(
    rows: Sequence[Mapping[str, object]],
    *,
    image_dir: Path,
    weights: Path,
    device: str,
    layer: int,
    img_w: int,
    img_h: int,
    roi_size: int,
    min_roi_size: int,
) -> tuple[np.ndarray, List[str]]:
    images = list_images(image_dir)
    extractor = FrozenYoloLayerExtractor(weights=weights, device=device, layer=int(layer))
    by_frame: Dict[int, List[int]] = {}
    for idx, row in enumerate(rows):
        by_frame.setdefault(_safe_int(row.get("frame_id")), []).append(idx)
    features: np.ndarray | None = None
    valid = np.zeros((len(rows),), dtype=np.float32)
    for frame_id in sorted(by_frame):
        image_path = images.get(frame_id)
        if image_path is None:
            continue
        fmap, _orig_w, _orig_h = extractor.layer_output(image_path, img_w=int(img_w), img_h=int(img_h))
        if fmap.ndim == 4:
            channels = int(fmap.shape[1])
        else:
            channels = int(fmap.shape[0])
        if features is None:
            features = np.zeros((len(rows), channels * 2), dtype=np.float32)
        for row_idx in by_frame[frame_id]:
            roi = feature_roi_xyxy(
                fmap,
                rows[row_idx]["box_tuple"],  # type: ignore[arg-type]
                img_w=int(img_w),
                img_h=int(img_h),
                roi_size=int(roi_size),
                min_roi_size=int(min_roi_size),
            )
            if roi is None:
                continue
            if roi.ndim == 4:
                roi = roi[0]
            pooled_mean = roi.mean(dim=(1, 2)).detach().cpu().numpy()
            pooled_max = roi.amax(dim=(1, 2)).detach().cpu().numpy()
            features[row_idx, :] = np.concatenate([pooled_mean, pooled_max]).astype(np.float32)
            valid[row_idx] = 1.0
    if features is None:
        features = np.zeros((len(rows), 0), dtype=np.float32)
    features = np.concatenate([features, valid[:, None]], axis=1)
    names = [f"roi_mean_c{idx}" for idx in range((features.shape[1] - 1) // 2)]
    names.extend(f"roi_max_c{idx}" for idx in range((features.shape[1] - 1) // 2))
    names.append("roi_valid")
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return features.astype(np.float32), names


def extract_roi_tensor_cache(
    rows: Sequence[Mapping[str, object]],
    *,
    image_dir: Path,
    weights: Path,
    device: str,
    layer: int,
    img_w: int,
    img_h: int,
    roi_size: int,
    min_roi_size: int,
) -> tuple[torch.Tensor, np.ndarray, int]:
    images = list_images(image_dir)
    extractor = FrozenYoloLayerExtractor(weights=weights, device=device, layer=int(layer))
    by_frame: Dict[int, List[int]] = {}
    for idx, row in enumerate(rows):
        by_frame.setdefault(_safe_int(row.get("frame_id")), []).append(idx)
    rois: torch.Tensor | None = None
    valid = np.zeros((len(rows),), dtype=np.int8)
    channels = 0
    for frame_id in sorted(by_frame):
        image_path = images.get(frame_id)
        if image_path is None:
            continue
        fmap, _orig_w, _orig_h = extractor.layer_output(image_path, img_w=int(img_w), img_h=int(img_h))
        channels = int(fmap.shape[1] if fmap.ndim == 4 else fmap.shape[0])
        if rois is None:
            rois = torch.zeros((len(rows), channels, int(roi_size), int(roi_size)), dtype=torch.float32)
        for row_idx in by_frame[frame_id]:
            roi = feature_roi_xyxy(
                fmap,
                rows[row_idx]["box_tuple"],  # type: ignore[arg-type]
                img_w=int(img_w),
                img_h=int(img_h),
                roi_size=int(roi_size),
                min_roi_size=int(min_roi_size),
            )
            if roi is None:
                continue
            if roi.ndim == 4:
                roi = roi[0]
            rois[row_idx] = roi.to(dtype=torch.float32)
            valid[row_idx] = 1
    if rois is None:
        rois = torch.zeros((len(rows), 0, int(roi_size), int(roi_size)), dtype=torch.float32)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return rois, valid, int(channels)


def roi_meanmax_matrix_from_tensor(rois: torch.Tensor, valid: np.ndarray) -> tuple[np.ndarray, List[str]]:
    if rois.ndim != 4:
        raise ValueError(f"Expected ROI tensor with 4 dims, got shape={tuple(rois.shape)}")
    if rois.shape[1] == 0:
        features = np.zeros((int(rois.shape[0]), 1), dtype=np.float32)
        return features, ["roi_valid"]
    means = rois.mean(dim=(2, 3)).numpy()
    maxes = rois.amax(dim=(2, 3)).numpy()
    features = np.concatenate([means, maxes, np.asarray(valid, dtype=np.float32)[:, None]], axis=1).astype(np.float32)
    names = [f"roi_mean_c{idx}" for idx in range(int(rois.shape[1]))]
    names.extend(f"roi_max_c{idx}" for idx in range(int(rois.shape[1])))
    names.append("roi_valid")
    return features, names


def _fit_logistic_probs(
    x: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if int(train_mask.sum()) == 0:
        raise RuntimeError("No training rows for model")
    if len(np.unique(labels[train_mask])) < 2:
        raise RuntimeError("Training rows contain only one class")
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    x_std = (x - mean) / std
    weights, bias = _train_logistic(x_std[train_mask], labels[train_mask], epochs=epochs, lr=lr, l2=l2)
    probs = _sigmoid(x_std @ weights + bias).astype(np.float32)
    return probs, mean.astype(np.float32), std.astype(np.float32), weights.astype(np.float32), float(bias)


def _fit_elastic_net_logistic_probs(
    x: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l1: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if int(train_mask.sum()) == 0:
        raise RuntimeError("No training rows for model")
    if len(np.unique(labels[train_mask])) < 2:
        raise RuntimeError("Training rows contain only one class")
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    x_std = (x - mean) / std
    x_train = x_std[train_mask].astype(np.float64)
    y_train = labels[train_mask].astype(np.float64)
    weights = np.zeros((x_train.shape[1],), dtype=np.float64)
    bias = 0.0
    for _epoch in range(int(epochs)):
        pred = _sigmoid(x_train @ weights + bias)
        err = pred - y_train
        grad_w = (x_train.T @ err) / max(len(y_train), 1) + float(l2) * weights
        grad_b = float(err.mean())
        weights -= float(lr) * grad_w
        bias -= float(lr) * grad_b
        shrink = float(lr) * float(l1)
        weights = np.sign(weights) * np.maximum(np.abs(weights) - shrink, 0.0)
    probs = _sigmoid(x_std @ weights + bias).astype(np.float32)
    return probs, mean.astype(np.float32), std.astype(np.float32), weights.astype(np.float32), float(bias)


def proposal_quality_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred_keep = probs >= float(threshold)
    positive = labels > 0.5
    negative = labels <= 0.5
    tp = int(np.logical_and(pred_keep, positive).sum())
    fp = int(np.logical_and(pred_keep, negative).sum())
    fn = int(np.logical_and(~pred_keep, positive).sum())
    tn = int(np.logical_and(~pred_keep, negative).sum())
    kept = tp + fp
    pos_n = int(positive.sum())
    neg_n = int(negative.sum())
    kept_precision = tp / kept if kept else 0.0
    positive_retention = tp / pos_n if pos_n else 0.0
    negative_reject_rate = tn / neg_n if neg_n else 0.0
    f1 = 2.0 * kept_precision * positive_retention / (kept_precision + positive_retention) if (kept_precision + positive_retention) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "kept": kept,
        "positive": pos_n,
        "negative": neg_n,
        "kept_precision": kept_precision,
        "positive_retention": positive_retention,
        "negative_reject_rate": negative_reject_rate,
        "f1": f1,
    }


def select_threshold(
    *,
    probs: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    guard_blocks: Sequence[FrameBlock],
    thresholds: Sequence[float],
    retention_guard: float,
    negative_reject_guard: float,
    kept_precision_guard: float,
) -> tuple[float, str, List[Dict[str, object]]]:
    candidates: List[tuple[float, float, float, float]] = []
    fallback_candidates: List[tuple[float, float, float, float]] = []
    rows: List[Dict[str, object]] = []
    for threshold in thresholds:
        block_metrics = []
        for block in guard_blocks:
            mask = _frame_mask(frame_ids, block)
            if not mask.any():
                metric = {
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 0,
                    "kept": 0,
                    "positive": 0,
                    "negative": 0,
                    "kept_precision": 0.0,
                    "positive_retention": 0.0,
                    "negative_reject_rate": 0.0,
                    "f1": 0.0,
                }
            else:
                metric = proposal_quality_metrics(probs[mask], labels[mask], float(threshold))
            block_metrics.append(metric)
            rows.append(
                {
                    "threshold": _fmt(float(threshold)),
                    "split": block.name,
                    **_metric_payload(metric),
                }
            )
        if all(
            metric["positive"] > 0
            and metric["negative"] > 0
            and metric["positive_retention"] >= float(retention_guard)
            and metric["negative_reject_rate"] >= float(negative_reject_guard)
            and metric["kept_precision"] >= float(kept_precision_guard)
            for metric in block_metrics
        ):
            candidates.append(
                (
                    float(threshold),
                    float(np.mean([metric["f1"] for metric in block_metrics])),
                    float(np.mean([metric["negative_reject_rate"] for metric in block_metrics])),
                    float(np.mean([metric["positive_retention"] for metric in block_metrics])),
                )
            )
        fallback_candidates.append(
            (
                float(threshold),
                float(np.mean([metric["f1"] for metric in block_metrics])),
                float(np.mean([metric["negative_reject_rate"] for metric in block_metrics])),
                float(np.mean([metric["positive_retention"] for metric in block_metrics])),
            )
        )
    if not candidates:
        selected, _f1, _rej, _ret = max(fallback_candidates, key=lambda item: (item[1], item[2], item[3], item[0]))
        return float(selected), "no_threshold_passed_selection_guards", rows
    selected, _f1, _rej, _ret = max(candidates, key=lambda item: (item[1], item[2], item[3], item[0]))
    return float(selected), "threshold_and_validation_guards", rows


def _metric_payload(metric: Mapping[str, float]) -> Dict[str, object]:
    return {
        "tp": int(metric["tp"]),
        "fp": int(metric["fp"]),
        "fn": int(metric["fn"]),
        "tn": int(metric["tn"]),
        "kept": int(metric["kept"]),
        "positive": int(metric["positive"]),
        "negative": int(metric["negative"]),
        "kept_precision": _fmt(float(metric["kept_precision"])),
        "positive_retention": _fmt(float(metric["positive_retention"])),
        "negative_reject_rate": _fmt(float(metric["negative_reject_rate"])),
        "f1": _fmt(float(metric["f1"])),
    }


def evaluate_by_block(
    *,
    rows: Sequence[Mapping[str, object]],
    probs: np.ndarray,
    labels: np.ndarray,
    blocks: Sequence[FrameBlock],
    feature_set: str,
    threshold: float,
) -> List[Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    out: List[Dict[str, object]] = []
    for block in blocks:
        mask = _frame_mask(frame_ids, block)
        metric = proposal_quality_metrics(probs[mask], labels[mask], float(threshold)) if mask.any() else {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "kept": 0,
            "positive": 0,
            "negative": 0,
            "kept_precision": 0.0,
            "positive_retention": 0.0,
            "negative_reject_rate": 0.0,
            "f1": 0.0,
        }
        auc = _auc(probs[mask], labels[mask]) if mask.any() else float("nan")
        out.append(
            {
                "feature_set": feature_set,
                "block": block.name,
                "frame_start": block.start,
                "frame_end": block.end,
                "threshold": _fmt(float(threshold)),
                "n": int(mask.sum()),
                "auc": _fmt(float(auc)),
                **_metric_payload(metric),
            }
        )
    return out


def summarize_feature_set(
    by_block_rows: Sequence[Mapping[str, object]],
    *,
    feature_set: str,
    score_reject_lookup: Mapping[str, float],
    args: argparse.Namespace,
) -> Dict[str, object]:
    rows = [row for row in by_block_rows if row.get("feature_set") == feature_set]
    required_blocks = {"validation_301_400", "test_401_500"}
    required = [row for row in rows if str(row.get("block")) in required_blocks]
    passes_required = all(
        _safe_float(row.get("positive_retention")) >= float(args.retention_guard)
        and _safe_float(row.get("negative_reject_rate")) >= float(args.negative_reject_guard)
        and _safe_float(row.get("kept_precision")) >= float(args.kept_precision_guard)
        for row in required
    ) and len(required) == len(required_blocks)
    mean_reject = float(np.mean([_safe_float(row.get("negative_reject_rate")) for row in required])) if required else float("nan")
    score_mean_reject = float(np.mean([score_reject_lookup.get(str(row.get("block")), float("nan")) for row in required])) if required else float("nan")
    improvement = mean_reject - score_mean_reject if math.isfinite(mean_reject) and math.isfinite(score_mean_reject) else float("nan")
    stress_rows = [row for row in rows if row.get("block") == "test_501_600"]
    stress_pass = int(bool(stress_rows) and _safe_float(stress_rows[0].get("positive_retention")) >= float(args.retention_guard))
    return {
        "feature_set": feature_set,
        "passes_required_blocks": int(passes_required),
        "mean_required_negative_reject_rate": _fmt(mean_reject),
        "score_only_mean_required_negative_reject_rate": _fmt(score_mean_reject),
        "negative_reject_improvement_vs_score": _fmt(improvement),
        "passes_score_improvement_guard": int(math.isfinite(improvement) and improvement >= float(args.score_improvement_guard)),
        "stress_501_600_positive_retention_pass": stress_pass,
        "overall_decision": "pass"
        if passes_required and feature_set != "score_only" and math.isfinite(improvement) and improvement >= float(args.score_improvement_guard)
        else ("partial" if passes_required else "fail"),
    }


def high_conf_fp_reduction_rows(
    *,
    rows: Sequence[Mapping[str, object]],
    probs_by_feature: Mapping[str, np.ndarray],
    blocks: Sequence[FrameBlock],
    thresholds: Mapping[str, float],
) -> List[Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels = _labels(rows)
    is_high = np.asarray([_safe_int(row.get("is_high_conf")) == 1 for row in rows], dtype=bool)
    out: List[Dict[str, object]] = []
    for feature_set, probs in probs_by_feature.items():
        threshold = float(thresholds[feature_set])
        for block in blocks:
            mask = _frame_mask(frame_ids, block) & is_high & (labels <= 0.5)
            total = int(mask.sum())
            rejected = int((probs[mask] < threshold).sum()) if total else 0
            out.append(
                {
                    "feature_set": feature_set,
                    "block": block.name,
                    "high_conf_unconfirmed_fp": total,
                    "rejected_high_conf_unconfirmed_fp": rejected,
                    "high_conf_fp_reject_rate": _fmt(rejected / total if total else float("nan")),
                    "threshold": _fmt(threshold),
                }
            )
    return out


def build_quality_head(variant: str, *, in_channels: int, args: argparse.Namespace) -> nn.Module:
    if variant == "gem_quality":
        return GemQualityHead(in_channels=int(in_channels))
    if variant == "gem_proj_quality":
        return build_reid_head(
            "gem_proj",
            in_channels=int(in_channels),
            num_classes=2,
            embed_dim=int(args.embed_dim),
            hidden_dim=int(args.hidden_dim),
            part_k=int(args.part_k),
        )
    if variant == "attn_gem_proj_quality":
        return build_reid_head(
            "attn_gem_proj",
            in_channels=int(in_channels),
            num_classes=2,
            embed_dim=int(args.embed_dim),
            hidden_dim=int(args.hidden_dim),
            part_k=int(args.part_k),
        )
    if variant == "part_attn_gem_proj_quality":
        return build_reid_head(
            "part_attn_gem_proj",
            in_channels=int(in_channels),
            num_classes=2,
            embed_dim=int(args.embed_dim),
            hidden_dim=int(args.hidden_dim),
            part_k=int(args.part_k),
        )
    raise ValueError(f"Unknown trainable quality variant: {variant}")


def train_quality_head(
    model: nn.Module,
    *,
    rois: torch.Tensor,
    labels: np.ndarray,
    train_mask: np.ndarray,
    seed: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, List[Dict[str, object]]]:
    set_seed(int(seed))
    device = torch.device(args.device)
    model.to(device)
    model.train()
    train_indices = np.nonzero(train_mask)[0].astype(np.int64)
    if train_indices.size == 0:
        raise RuntimeError("No training rows for quality head")
    y_train = labels[train_indices].astype(np.int64)
    class_counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = float(len(y_train)) / np.maximum(2.0 * class_counts, 1.0)
    class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.quality_lr), weight_decay=float(args.weight_decay))
    history: List[Dict[str, object]] = []
    rng = np.random.default_rng(int(seed))
    for epoch in range(1, int(args.epochs) + 1):
        shuffled = train_indices.copy()
        rng.shuffle(shuffled)
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        for start in range(0, len(shuffled), int(args.batch_size)):
            batch_idx = shuffled[start : start + int(args.batch_size)]
            x = rois[batch_idx].to(device, non_blocking=True)
            y = torch.as_tensor(labels[batch_idx].astype(np.int64), dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            _emb, logits = model(x)
            if logits is None:
                raise RuntimeError("Quality head did not return logits")
            loss = F.cross_entropy(logits, y, weight=class_weight)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(len(batch_idx))
            pred = logits.argmax(dim=1)
            total_correct += int(pred.eq(y).sum().detach().cpu())
            total_count += int(len(batch_idx))
        history.append(
            {
                "epoch": int(epoch),
                "loss": _fmt(total_loss / max(total_count, 1)),
                "train_accuracy": _fmt(total_correct / max(total_count, 1)),
                "gem_p": _fmt(gem_p_value(model) if gem_p_value(model) is not None else float("nan")),
            }
        )
    return predict_quality_probs(model, rois=rois, device=device, batch_size=int(args.eval_batch_size)), history


@torch.no_grad()
def predict_quality_probs(model: nn.Module, *, rois: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    model.to(device)
    model.eval()
    probs: List[np.ndarray] = []
    for start in range(0, int(rois.shape[0]), int(batch_size)):
        batch = rois[start : start + int(batch_size)].to(device, non_blocking=True)
        _emb, logits = model(batch)
        if logits is None:
            raise RuntimeError("Quality head did not return logits")
        prob = torch.softmax(logits, dim=1)[:, 1]
        probs.append(prob.detach().cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float32) if probs else np.zeros((0,), dtype=np.float32)


def seed_passes(rows: Sequence[Mapping[str, object]], *, variant: str, seed: str, args: argparse.Namespace) -> int:
    required_blocks = {"validation_301_400", "test_401_500"}
    selected = [
        row
        for row in rows
        if row.get("feature_set") == variant and str(row.get("seed")) == str(seed) and row.get("block") in required_blocks
    ]
    return int(
        len(selected) == len(required_blocks)
        and all(
            _safe_float(row.get("positive_retention")) >= float(args.retention_guard)
            and _safe_float(row.get("negative_reject_rate")) >= float(args.negative_reject_guard)
            and _safe_float(row.get("kept_precision")) >= float(args.kept_precision_guard)
            for row in selected
        )
    )


def summarize_quality_variants(
    metric_rows: Sequence[Mapping[str, object]],
    *,
    variants: Sequence[str],
    seeds_by_variant: Mapping[str, Sequence[str]],
    baseline_variant: str,
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    required_blocks = {"validation_301_400", "test_401_500"}

    def mean_for(variant: str, field: str) -> float:
        values = [
            _safe_float(row.get(field), float("nan"))
            for row in metric_rows
            if row.get("feature_set") == variant and row.get("block") in required_blocks
        ]
        values = [value for value in values if math.isfinite(value)]
        return float(np.mean(values)) if values else float("nan")

    baseline_reject = mean_for(baseline_variant, "negative_reject_rate")
    baseline_precision_401 = np.mean(
        [
            _safe_float(row.get("kept_precision"), float("nan"))
            for row in metric_rows
            if row.get("feature_set") == baseline_variant and row.get("block") == "test_401_500"
        ]
    )
    out: List[Dict[str, object]] = []
    for variant in variants:
        seed_values = [str(seed) for seed in seeds_by_variant.get(variant, ["0"])]
        pass_count = sum(seed_passes(metric_rows, variant=variant, seed=seed, args=args) for seed in seed_values)
        mean_reject = mean_for(variant, "negative_reject_rate")
        mean_precision_401 = np.mean(
            [
                _safe_float(row.get("kept_precision"), float("nan"))
                for row in metric_rows
                if row.get("feature_set") == variant and row.get("block") == "test_401_500"
            ]
        )
        reject_gain = mean_reject - baseline_reject if math.isfinite(mean_reject) and math.isfinite(baseline_reject) else float("nan")
        precision_gain = mean_precision_401 - baseline_precision_401 if math.isfinite(mean_precision_401) and math.isfinite(baseline_precision_401) else float("nan")
        stress_precision_values = [
            _safe_float(row.get("kept_precision"), float("nan"))
            for row in metric_rows
            if row.get("feature_set") == variant and row.get("block") == "test_501_600"
        ]
        stress_precision = float(np.nanmean(stress_precision_values)) if stress_precision_values else float("nan")
        passes_comparison = int(
            (math.isfinite(reject_gain) and reject_gain >= float(args.score_improvement_guard))
            or (math.isfinite(precision_gain) and precision_gain >= 0.05)
        )
        enough_seed_passes = pass_count >= 2 if len(seed_values) >= 3 else pass_count >= 1
        if enough_seed_passes and passes_comparison and math.isfinite(stress_precision) and stress_precision >= 0.50:
            decision = "pass"
        elif enough_seed_passes and passes_comparison:
            decision = "partial"
        else:
            decision = "fail"
        out.append(
            {
                "feature_set": variant,
                "seed_count": len(seed_values),
                "pass_seed_count": pass_count,
                "mean_required_negative_reject_rate": _fmt(mean_reject),
                "baseline_required_negative_reject_rate": _fmt(baseline_reject),
                "negative_reject_gain_vs_baseline": _fmt(reject_gain),
                "mean_test_401_500_precision": _fmt(mean_precision_401),
                "precision_gain_401_500_vs_baseline": _fmt(precision_gain),
                "mean_stress_501_600_precision": _fmt(stress_precision),
                "passes_comparison_guard": passes_comparison,
                "overall_decision": decision,
            }
        )
    return out


def run_quality_variant_experiment(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    rows: Sequence[Mapping[str, object]],
    binary: np.ndarray,
    binary_rows: Sequence[Mapping[str, object]],
    t0: float,
) -> None:
    roi_tensor, roi_valid, in_channels = extract_roi_tensor_cache(
        rows,
        image_dir=args.image_dir,
        weights=args.weights,
        device=args.device,
        layer=int(args.layer),
        img_w=int(args.img_w),
        img_h=int(args.img_h),
        roi_size=int(args.roi_size),
        min_roi_size=int(args.min_roi_size),
    )
    scalar_all = _matrix_from_rows(rows, SCALAR_FEATURES)
    score_all = _matrix_from_rows(rows, ("score",))
    roi_meanmax_all, roi_names = roi_meanmax_matrix_from_tensor(roi_tensor, roi_valid)
    torch.save(
        {
            "rois": roi_tensor,
            "roi_valid": roi_valid,
            "frame_ids": np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32),
            "proposal_indices": np.asarray([_safe_int(row.get("proposal_index")) for row in rows], dtype=np.int32),
            "labels": np.asarray([_safe_int(row.get("label"), -1) for row in rows], dtype=np.int8),
            "is_binary": binary.astype(np.int8),
            "layer": int(args.layer),
            "roi_size": int(args.roi_size),
        },
        output_dir / "proposal_quality_roi_cache.pt",
    )
    np.savez_compressed(
        output_dir / "proposal_quality_feature_cache.npz",
        frame_id=np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32),
        proposal_index=np.asarray([_safe_int(row.get("proposal_index")) for row in rows], dtype=np.int32),
        label=np.asarray([_safe_int(row.get("label"), -1) for row in rows], dtype=np.int8),
        is_binary=binary.astype(np.int8),
        scalar_features=scalar_all.astype(np.float32),
        roi_meanmax_features=roi_meanmax_all.astype(np.float32),
        scalar_feature_names=np.asarray(SCALAR_FEATURES),
        roi_feature_names=np.asarray(roi_names),
    )

    train_block = FrameBlock(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_block = FrameBlock(f"validation_{args.validation_block[0]}_{args.validation_block[1]}", int(args.validation_block[0]), int(args.validation_block[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    overall_block = FrameBlock("overall", int(args.frame_start), int(args.frame_end))
    eval_blocks = [overall_block, train_block, *threshold_blocks, validation_block, *test_blocks]
    selection_blocks = [*threshold_blocks, validation_block]
    thresholds = _threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    frame_ids_all = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels_all = _labels(rows)
    frame_ids = frame_ids_all[binary]
    labels = labels_all[binary]
    train_mask = _frame_mask(frame_ids, train_block)
    rois_binary = roi_tensor[binary]

    metric_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    history_rows: List[Dict[str, object]] = []
    high_conf_rows: List[Dict[str, object]] = []
    probs_for_samples: Dict[str, np.ndarray] = {}
    thresholds_for_samples: Dict[str, float] = {}
    seeds_by_variant: Dict[str, List[str]] = {}

    for variant in args.quality_variants:
        if variant == "score_only":
            variant_seeds = ["0"]
        elif variant == "roi_meanmax_logistic":
            variant_seeds = ["0"]
        else:
            variant_seeds = [str(seed) for seed in args.seeds]
        seeds_by_variant[variant] = variant_seeds
        for seed_text in variant_seeds:
            seed = int(seed_text)
            if variant == "score_only":
                probs = np.clip(score_all[binary, 0], 0.0, 1.0).astype(np.float32)
                feature_count = 1
                checkpoint_path = ""
                gem_p = float("nan")
            elif variant == "roi_meanmax_logistic":
                matrix = roi_meanmax_all[binary]
                probs, _mean, _std, _weights, _bias = _fit_logistic_probs(
                    matrix,
                    labels,
                    train_mask,
                    epochs=int(args.epochs),
                    lr=float(args.lr),
                    l2=float(args.l2),
                )
                feature_count = int(matrix.shape[1])
                checkpoint_path = ""
                gem_p = float("nan")
            else:
                model = build_quality_head(variant, in_channels=int(in_channels), args=args)
                probs, history = train_quality_head(
                    model,
                    rois=rois_binary,
                    labels=labels,
                    train_mask=train_mask,
                    seed=seed,
                    args=args,
                )
                gem_p = gem_p_value(model) if gem_p_value(model) is not None else float("nan")
                checkpoint_path = str(output_dir / f"{variant}_seed{seed}_quality_head.pt")
                torch.save(
                    {
                        "variant": variant,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "args": {
                            "in_channels": int(in_channels),
                            "embed_dim": int(args.embed_dim),
                            "hidden_dim": int(args.hidden_dim),
                            "part_k": int(args.part_k),
                            "layer": int(args.layer),
                            "roi_size": int(args.roi_size),
                        },
                    },
                    checkpoint_path,
                )
                feature_count = int(in_channels)
                for row in history:
                    history_rows.append({"feature_set": variant, "seed": seed, **row})
            selected_threshold, selection_rule, audit_rows = select_threshold(
                probs=probs,
                labels=labels,
                frame_ids=frame_ids,
                guard_blocks=selection_blocks,
                thresholds=thresholds,
                retention_guard=float(args.retention_guard),
                negative_reject_guard=float(args.negative_reject_guard),
                kept_precision_guard=float(args.kept_precision_guard),
            )
            for row in audit_rows:
                threshold_rows.append(
                    {
                        "feature_set": variant,
                        "seed": seed_text,
                        "selection_rule": selection_rule,
                        "checkpoint_path": checkpoint_path,
                        **row,
                    }
                )
            block_rows = evaluate_by_block(
                rows=binary_rows,
                probs=probs,
                labels=labels,
                blocks=eval_blocks,
                feature_set=variant,
                threshold=float(selected_threshold),
            )
            for row in block_rows:
                row["seed"] = seed_text
                row["selection_rule"] = selection_rule
                row["selected_threshold"] = _fmt(float(selected_threshold))
                row["n_features"] = int(feature_count)
                row["gem_p"] = _fmt(float(gem_p))
                row["checkpoint_path"] = checkpoint_path
            metric_rows.extend(block_rows)
            one_high_conf = high_conf_fp_reduction_rows(
                rows=binary_rows,
                probs_by_feature={variant: probs},
                blocks=eval_blocks,
                thresholds={variant: float(selected_threshold)},
            )
            for row in one_high_conf:
                row["seed"] = seed_text
            high_conf_rows.extend(one_high_conf)
            sample_key = variant if seed_text == "0" else f"{variant}_seed{seed_text}"
            probs_for_samples[sample_key] = probs
            thresholds_for_samples[sample_key] = float(selected_threshold)

    variant_summary = summarize_quality_variants(
        metric_rows,
        variants=list(args.quality_variants),
        seeds_by_variant=seeds_by_variant,
        baseline_variant="roi_meanmax_logistic" if "roi_meanmax_logistic" in args.quality_variants else "score_only",
        args=args,
    )

    binary_index_by_row: Dict[int, int] = {}
    next_binary_idx = 0
    for row_idx, keep in enumerate(binary):
        if keep:
            binary_index_by_row[row_idx] = next_binary_idx
            next_binary_idx += 1
    sample_rows: List[Dict[str, object]] = []
    for row_idx, row in enumerate(rows):
        item: Dict[str, object] = {
            key: row.get(key, "")
            for key in (
                "frame_id",
                "proposal_index",
                "score",
                "class_id",
                "box_xyxy",
                "subset",
                "is_high_conf",
                "is_low_conf_promotion_like",
                "overlaps_b0",
                "oracle_label",
                "label",
                "is_binary",
                "area_frac",
                "aspect",
                "edge_distance_norm",
                "proposal_count_frame",
                "b0_count_frame",
                "gt_count_frame",
            )
        }
        if binary[row_idx]:
            bin_idx = binary_index_by_row[row_idx]
            for key, probs in probs_for_samples.items():
                item[f"{key}_prob"] = _fmt(float(probs[bin_idx]))
                item[f"{key}_threshold"] = _fmt(float(thresholds_for_samples[key]))
        sample_rows.append(item)

    write_csv(output_dir / "proposal_quality_samples.csv", sample_rows, list(sample_rows[0].keys()) if sample_rows else ["frame_id"])
    write_csv(output_dir / "proposal_quality_training_history.csv", history_rows, list(history_rows[0].keys()) if history_rows else ["feature_set", "seed", "epoch"])
    write_csv(output_dir / "proposal_quality_variant_summary.csv", variant_summary, list(variant_summary[0].keys()) if variant_summary else ["feature_set"])
    write_csv(output_dir / "proposal_quality_filter_by_block.csv", metric_rows, list(metric_rows[0].keys()) if metric_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_model_metrics.csv", metric_rows, list(metric_rows[0].keys()) if metric_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_threshold_selection.csv", threshold_rows, list(threshold_rows[0].keys()) if threshold_rows else ["feature_set"])
    write_csv(output_dir / "high_conf_fp_reduction.csv", high_conf_rows, list(high_conf_rows[0].keys()) if high_conf_rows else ["feature_set"])
    # Compatibility with exp_004 output naming.
    write_csv(output_dir / "proposal_quality_filter_summary.csv", variant_summary, list(variant_summary[0].keys()) if variant_summary else ["feature_set"])

    metadata = {
        "experiment_id": str(args.experiment_id),
        "label_csv": str(args.label_csv),
        "image_dir": str(args.image_dir),
        "weights": str(args.weights),
        "output_dir": str(output_dir),
        "device": args.device,
        "frames": [int(args.frame_start), int(args.frame_end)],
        "match_iou": float(args.match_iou),
        "persistence_window": int(args.persistence_window),
        "quality_variants": list(args.quality_variants),
        "seeds": [int(seed) for seed in args.seeds],
        "n_rows": len(rows),
        "n_binary_rows": len(binary_rows),
        "n_ambiguous_rows": int((~binary).sum()),
        "elapsed_sec": time.perf_counter() - t0,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)


def main() -> None:
    args = _parse_args()
    t0 = time.perf_counter()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_labeled_samples(
        args.label_csv,
        frame_start=int(args.frame_start),
        frame_end=int(args.frame_end),
        match_iou=float(args.match_iou),
        persistence_window=int(args.persistence_window),
        img_w=int(args.img_w),
        img_h=int(args.img_h),
    )
    if not rows:
        raise RuntimeError("No proposal labels selected")
    rows = add_temporal_proposal_features(
        rows,
        iou_thres=float(args.temporal_track_iou),
        max_gap=int(args.temporal_track_max_gap),
        center_dist_diag_factor=float(args.temporal_center_dist_diag_factor),
    )
    binary = _binary_mask(rows)
    binary_rows = [row for row, keep in zip(rows, binary) if keep]
    if not binary_rows:
        raise RuntimeError("No positive/negative rows selected after excluding ambiguous proposals")
    if args.quality_variants:
        run_quality_variant_experiment(args=args, output_dir=output_dir, rows=rows, binary=binary, binary_rows=binary_rows, t0=t0)
        return

    scalar_all = _matrix_from_rows(rows, SCALAR_FEATURES)
    score_all = _matrix_from_rows(rows, ("score",))
    temporal_all = _matrix_from_rows(rows, TEMPORAL_FEATURES)
    needs_roi = any("roi" in str(name) for name in args.feature_sets)
    if needs_roi:
        roi_features, roi_names = extract_roi_meanmax_features(
            rows,
            image_dir=args.image_dir,
            weights=args.weights,
            device=args.device,
            layer=int(args.layer),
            img_w=int(args.img_w),
            img_h=int(args.img_h),
            roi_size=int(args.roi_size),
            min_roi_size=int(args.min_roi_size),
        )
    else:
        roi_features = np.zeros((len(rows), 0), dtype=np.float32)
        roi_names = []

    feature_matrices: Dict[str, tuple[np.ndarray, tuple[str, ...]]] = {
        "score_only": (score_all, ("score",)),
        "scalar": (scalar_all, SCALAR_FEATURES),
        "temporal": (temporal_all, TEMPORAL_FEATURES),
        "scalar_temporal": (np.concatenate([scalar_all, temporal_all], axis=1), (*SCALAR_FEATURES, *TEMPORAL_FEATURES)),
        "temporal_elastic": (temporal_all, TEMPORAL_FEATURES),
        "scalar_temporal_elastic": (np.concatenate([scalar_all, temporal_all], axis=1), (*SCALAR_FEATURES, *TEMPORAL_FEATURES)),
        "roi_meanmax": (roi_features, tuple(roi_names)),
        "roi_scalar": (np.concatenate([roi_features, scalar_all], axis=1), (*roi_names, *SCALAR_FEATURES)),
        "roi_temporal": (np.concatenate([roi_features, temporal_all], axis=1), (*roi_names, *TEMPORAL_FEATURES)),
        "roi_scalar_temporal": (
            np.concatenate([roi_features, scalar_all, temporal_all], axis=1),
            (*roi_names, *SCALAR_FEATURES, *TEMPORAL_FEATURES),
        ),
    }

    np.savez_compressed(
        output_dir / "proposal_quality_feature_cache.npz",
        frame_id=np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32),
        proposal_index=np.asarray([_safe_int(row.get("proposal_index")) for row in rows], dtype=np.int32),
        label=np.asarray([_safe_int(row.get("label"), -1) for row in rows], dtype=np.int8),
        is_binary=binary.astype(np.int8),
        scalar_features=scalar_all.astype(np.float32),
        roi_meanmax_features=roi_features.astype(np.float32),
        temporal_features=temporal_all.astype(np.float32),
        scalar_feature_names=np.asarray(SCALAR_FEATURES),
        roi_feature_names=np.asarray(roi_names),
        temporal_feature_names=np.asarray(TEMPORAL_FEATURES),
    )

    train_block = FrameBlock(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_block = FrameBlock(f"validation_{args.validation_block[0]}_{args.validation_block[1]}", int(args.validation_block[0]), int(args.validation_block[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    overall_block = FrameBlock("overall", int(args.frame_start), int(args.frame_end))
    eval_blocks = [overall_block, train_block, *threshold_blocks, validation_block, *test_blocks]
    selection_blocks = [*threshold_blocks, validation_block]
    thresholds = _threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    frame_ids_all = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels_all = _labels(rows)
    frame_ids = frame_ids_all[binary]
    labels = labels_all[binary]
    train_mask = _frame_mask(frame_ids, train_block)

    model_results: Dict[str, ModelResult] = {}
    threshold_rows: List[Dict[str, object]] = []
    model_metric_rows: List[Dict[str, object]] = []
    weight_rows: List[Dict[str, object]] = []
    probs_by_feature: Dict[str, np.ndarray] = {}
    selected_thresholds: Dict[str, float] = {}

    for feature_set in args.feature_sets:
        if feature_set not in feature_matrices:
            raise ValueError(f"Unknown feature set: {feature_set}")
        matrix_all, feature_names = feature_matrices[feature_set]
        matrix = matrix_all[binary]
        if feature_set == "score_only":
            probs = np.clip(matrix[:, 0], 0.0, 1.0).astype(np.float32)
            model_kind = "score_passthrough"
            threshold, rule, audit_rows = select_threshold(
                probs=probs,
                labels=labels,
                frame_ids=frame_ids,
                guard_blocks=selection_blocks,
                thresholds=thresholds,
                retention_guard=float(args.retention_guard),
                negative_reject_guard=float(args.negative_reject_guard),
                kept_precision_guard=float(args.kept_precision_guard),
            )
        else:
            elastic = feature_set.endswith("_elastic")
            model_kind = "elastic_net_logistic" if elastic else "l2_logistic"
            if elastic:
                probs, mean, std, weights, bias = _fit_elastic_net_logistic_probs(
                    matrix,
                    labels,
                    train_mask,
                    epochs=int(args.epochs),
                    lr=float(args.lr),
                    l1=float(args.elastic_net_l1),
                    l2=float(args.l2),
                )
            else:
                probs, mean, std, weights, bias = _fit_logistic_probs(
                    matrix,
                    labels,
                    train_mask,
                    epochs=int(args.epochs),
                    lr=float(args.lr),
                    l2=float(args.l2),
                )
            for name, mu, sigma, weight in zip(feature_names, mean, std, weights):
                weight_rows.append(
                    {
                        "feature_set": feature_set,
                        "model_kind": model_kind,
                        "feature": name,
                        "standardized_weight": _fmt(float(weight)),
                        "abs_standardized_weight": _fmt(abs(float(weight))),
                        "train_mean": _fmt(float(mu)),
                        "train_std": _fmt(float(sigma)),
                        "is_nonzero": int(abs(float(weight)) > 1.0e-8),
                    }
                )
            weight_rows.append(
                {
                    "feature_set": feature_set,
                    "model_kind": model_kind,
                    "feature": "__bias__",
                    "standardized_weight": _fmt(float(bias)),
                    "abs_standardized_weight": _fmt(abs(float(bias))),
                    "train_mean": "",
                    "train_std": "",
                    "is_nonzero": int(abs(float(bias)) > 1.0e-8),
                }
            )
            threshold, rule, audit_rows = select_threshold(
                probs=probs,
                labels=labels,
                frame_ids=frame_ids,
                guard_blocks=selection_blocks,
                thresholds=thresholds,
                retention_guard=float(args.retention_guard),
                negative_reject_guard=float(args.negative_reject_guard),
                kept_precision_guard=float(args.kept_precision_guard),
            )
        model_results[feature_set] = ModelResult(
            feature_set=feature_set,
            probs=probs,
            selected_threshold=float(threshold),
            selection_rule=rule,
            feature_names=tuple(feature_names),
        )
        probs_by_feature[feature_set] = probs
        selected_thresholds[feature_set] = float(threshold)
        for audit in audit_rows:
            threshold_rows.append({"feature_set": feature_set, "model_kind": model_kind, "selection_rule": rule, **audit})
        model_metric_rows.extend(
            [
                {"model_kind": model_kind, **row}
                for row in evaluate_by_block(
                    rows=binary_rows,
                    probs=probs,
                    labels=labels,
                    blocks=eval_blocks,
                    feature_set=feature_set,
                    threshold=float(threshold),
                )
            ]
        )

    score_reject_lookup = {
        str(row["block"]): _safe_float(row.get("negative_reject_rate"), float("nan"))
        for row in model_metric_rows
        if row.get("feature_set") == "score_only"
    }
    summary_rows = [
        {
            "feature_set": feature_set,
            "selected_threshold": _fmt(result.selected_threshold),
            "selection_rule": result.selection_rule,
            "n_features": len(result.feature_names),
            "model_kind": "score_passthrough"
            if feature_set == "score_only"
            else ("elastic_net_logistic" if feature_set.endswith("_elastic") else "l2_logistic"),
            "nonzero_features": sum(
                1
                for row in weight_rows
                if row.get("feature_set") == feature_set and row.get("feature") != "__bias__" and int(row.get("is_nonzero", 0)) == 1
            ),
            **summarize_feature_set(model_metric_rows, feature_set=feature_set, score_reject_lookup=score_reject_lookup, args=args),
        }
        for feature_set, result in model_results.items()
    ]

    binary_index_by_row: Dict[int, int] = {}
    next_binary_idx = 0
    for row_idx, keep in enumerate(binary):
        if keep:
            binary_index_by_row[row_idx] = next_binary_idx
            next_binary_idx += 1

    sample_rows: List[Dict[str, object]] = []
    for row_idx, row in enumerate(rows):
        item: Dict[str, object] = {
            key: row.get(key, "")
            for key in (
                "frame_id",
                "proposal_index",
                "score",
                "class_id",
                "box_xyxy",
                "subset",
                "is_high_conf",
                "is_low_conf_promotion_like",
                "overlaps_b0",
                "oracle_label",
                "label",
                "is_binary",
                "area_frac",
                "aspect",
                "edge_distance_norm",
                "proposal_count_frame",
                "b0_count_frame",
                "gt_count_frame",
                "track_id",
                *TEMPORAL_FEATURES,
            )
        }
        if binary[row_idx]:
            bin_idx = binary_index_by_row[row_idx]
            for feature_set, probs in probs_by_feature.items():
                item[f"{feature_set}_prob"] = _fmt(float(probs[bin_idx]))
        sample_rows.append(item)

    high_conf_rows = high_conf_fp_reduction_rows(
        rows=binary_rows,
        probs_by_feature=probs_by_feature,
        blocks=eval_blocks,
        thresholds=selected_thresholds,
    )

    write_csv(output_dir / "proposal_quality_samples.csv", sample_rows, list(sample_rows[0].keys()) if sample_rows else ["frame_id"])
    write_csv(output_dir / "proposal_quality_model_metrics.csv", model_metric_rows, list(model_metric_rows[0].keys()) if model_metric_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_threshold_selection.csv", threshold_rows, list(threshold_rows[0].keys()) if threshold_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_filter_by_block.csv", model_metric_rows, list(model_metric_rows[0].keys()) if model_metric_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_filter_summary.csv", summary_rows, list(summary_rows[0].keys()) if summary_rows else ["feature_set"])
    write_csv(output_dir / "proposal_quality_feature_weights.csv", weight_rows, list(weight_rows[0].keys()) if weight_rows else ["feature_set"])
    write_csv(output_dir / "high_conf_fp_reduction.csv", high_conf_rows, list(high_conf_rows[0].keys()) if high_conf_rows else ["feature_set"])

    metadata = {
        "experiment_id": str(args.experiment_id),
        "label_csv": str(args.label_csv),
        "image_dir": str(args.image_dir),
        "weights": str(args.weights),
        "output_dir": str(output_dir),
        "device": args.device,
        "frames": [int(args.frame_start), int(args.frame_end)],
        "match_iou": float(args.match_iou),
        "persistence_window": int(args.persistence_window),
        "feature_sets": list(args.feature_sets),
        "temporal_features": list(TEMPORAL_FEATURES),
        "temporal_track_iou": float(args.temporal_track_iou),
        "temporal_track_max_gap": int(args.temporal_track_max_gap),
        "temporal_center_dist_diag_factor": float(args.temporal_center_dist_diag_factor),
        "elastic_net_l1": float(args.elastic_net_l1),
        "n_rows": len(rows),
        "n_binary_rows": len(binary_rows),
        "n_ambiguous_rows": int((~binary).sum()),
        "elapsed_sec": time.perf_counter() - t0,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
