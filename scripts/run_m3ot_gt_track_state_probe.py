#!/usr/bin/env python3
"""Probe GT-track state as an upper-bound M3OT promotion feature source."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np


OLD16_FEATURES = (
    "local_score",
    "support_score",
    "reid_similarity",
    "reid_margin",
    "local_quality",
    "support_quality",
    "mutual",
    "tracklet_score_after",
    "tracklet_age",
    "tracklet_frame_gap",
    "local_area",
    "local_aspect",
    "local_edge_distance",
    "support_area",
    "support_aspect",
    "support_edge_distance",
)
TEMPORAL_COUNT_FEATURES = ("temporal_count",)
AGE_ONLY_FEATURES = (
    "local_gt_track_age",
    "support_gt_track_age",
    "min_gt_track_age",
    "max_gt_track_age",
    "local_gt_track_visibility",
    "support_gt_track_visibility",
    "both_gt_matched",
)
ORACLE_ASSOCIATION_FEATURES = (
    "same_gt_track_id",
    "gt_track_age_abs_diff",
    "local_gt_track_iou",
    "support_gt_track_iou",
)


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xyxy: tuple[float, float, float, float]
    visibility: float


@dataclass(frozen=True)
class MatchedTrack:
    track_id: int
    iou: float
    age: int
    visibility: float


@dataclass(frozen=True)
class FrameRange:
    name: str
    start: int
    end: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GT-track-state upper-bound probe for M3OT promotion candidates.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--gt-match-iou", type=float, default=0.50)
    parser.add_argument("--train-frames", type=int, nargs=2, default=[1, 200])
    parser.add_argument("--threshold-blocks", type=int, nargs="+", default=[201, 250, 251, 300])
    parser.add_argument("--validation-guard", type=int, nargs=2, default=[301, 400])
    parser.add_argument("--test-blocks", type=int, nargs="+", default=[401, 500, 501, 600])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.50, 0.60, 0.70, 0.80, 0.90])
    parser.add_argument("--precision-guard", type=float, default=0.86)
    parser.add_argument("--precision-drop-max", type=float, default=0.002)
    parser.add_argument("--success-f1-gain", type=float, default=0.03)
    parser.add_argument("--success-feature-auc", type=float, default=0.65)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.01)
    return parser.parse_args()


def _fmt(value: float) -> str:
    if not math.isfinite(float(value)):
        return ""
    return f"{float(value):.6f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def parse_box(value: str) -> tuple[float, float, float, float]:
    parts = [float(item) for item in str(value).split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected xyxy box with 4 values, got: {value}")
    return parts[0], parts[1], parts[2], parts[3]


def xywh_to_xyxy(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    return float(x), float(y), float(x) + float(w), float(y) + float(h)


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_mot_boxes(path: Path) -> Dict[int, List[MotBox]]:
    by_frame: Dict[int, List[MotBox]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 comma-separated values")
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            if w <= 0.0 or h <= 0.0:
                continue
            by_frame.setdefault(frame_id, []).append(
                MotBox(frame_id=frame_id, track_id=track_id, box_xyxy=xywh_to_xyxy(x, y, w, h), visibility=visibility)
            )
    return by_frame


def build_track_ages(gt_by_frame: Mapping[int, Sequence[MotBox]]) -> Dict[tuple[int, int], int]:
    ages: Dict[tuple[int, int], int] = {}
    prev_frame_by_track: Dict[int, int] = {}
    age_by_track: Dict[int, int] = {}
    for frame_id in sorted(gt_by_frame):
        for box in gt_by_frame[frame_id]:
            prev_frame = prev_frame_by_track.get(int(box.track_id))
            if prev_frame == int(frame_id) - 1:
                age = int(age_by_track.get(int(box.track_id), 0)) + 1
            else:
                age = 1
            prev_frame_by_track[int(box.track_id)] = int(frame_id)
            age_by_track[int(box.track_id)] = age
            ages[(int(frame_id), int(box.track_id))] = age
    return ages


def match_track(
    box: Sequence[float],
    frame_id: int,
    gt_by_frame: Mapping[int, Sequence[MotBox]],
    track_ages: Mapping[tuple[int, int], int],
    *,
    iou_thres: float,
) -> MatchedTrack:
    best: MotBox | None = None
    best_iou = 0.0
    for gt in gt_by_frame.get(int(frame_id), ()):
        value = iou_xyxy(box, gt.box_xyxy)
        if value > best_iou:
            best_iou = float(value)
            best = gt
    if best is None or best_iou < float(iou_thres):
        return MatchedTrack(track_id=-1, iou=best_iou, age=0, visibility=0.0)
    return MatchedTrack(
        track_id=int(best.track_id),
        iou=float(best_iou),
        age=int(track_ages.get((int(frame_id), int(best.track_id)), 1)),
        visibility=float(best.visibility),
    )


def _read_candidate_rows(path: Path, *, frame_start: int, frame_end: int) -> List[Dict[str, str]]:
    required = {"frame_id", "label", "local_box", "support_box", *OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows:
        missing = sorted(required - set(rows[0].keys()))
        if missing:
            raise RuntimeError(f"{path} missing required columns: {missing}")
    selected = [
        row
        for row in rows
        if int(float(row["frame_id"])) >= int(frame_start) and int(float(row["frame_id"])) <= int(frame_end)
    ]
    selected.sort(key=lambda row: (int(float(row["frame_id"])), row.get("mode", ""), int(float(row.get("local_index", 0)))))
    return selected


def enrich_rows_with_gt_track(
    rows: Sequence[Mapping[str, str]],
    gt_a: Mapping[int, Sequence[MotBox]],
    gt_b: Mapping[int, Sequence[MotBox]],
    *,
    gt_match_iou: float,
) -> tuple[List[Dict[str, object]], List[float]]:
    ages_a = build_track_ages(gt_a)
    ages_b = build_track_ages(gt_b)
    enriched: List[Dict[str, object]] = []
    timings: List[float] = []
    for row in rows:
        t0 = time.perf_counter()
        frame_id = int(float(row["frame_id"]))
        local_match = match_track(parse_box(str(row["local_box"])), frame_id, gt_a, ages_a, iou_thres=float(gt_match_iou))
        support_match = match_track(parse_box(str(row["support_box"])), frame_id, gt_b, ages_b, iou_thres=float(gt_match_iou))
        both_gt_matched = int(local_match.track_id >= 0 and support_match.track_id >= 0)
        same_gt_track_id = int(both_gt_matched and int(local_match.track_id) == int(support_match.track_id))
        age_abs_diff = abs(int(local_match.age) - int(support_match.age)) if both_gt_matched else 0
        features = {
            "local_gt_track_id": int(local_match.track_id),
            "support_gt_track_id": int(support_match.track_id),
            "local_gt_track_iou": float(local_match.iou),
            "support_gt_track_iou": float(support_match.iou),
            "local_gt_track_age": int(local_match.age),
            "support_gt_track_age": int(support_match.age),
            "min_gt_track_age": min(int(local_match.age), int(support_match.age)) if both_gt_matched else 0,
            "max_gt_track_age": max(int(local_match.age), int(support_match.age)) if both_gt_matched else 0,
            "local_gt_track_visibility": float(local_match.visibility),
            "support_gt_track_visibility": float(support_match.visibility),
            "both_gt_matched": int(both_gt_matched),
            "same_gt_track_id": int(same_gt_track_id),
            "gt_track_age_abs_diff": int(age_abs_diff),
        }
        item: Dict[str, object] = dict(row)
        for name, value in features.items():
            item[name] = _fmt(float(value)) if isinstance(value, float) else int(value)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings.append(float(elapsed_ms))
        enriched.append(item)
    return enriched, timings


def _parse_blocks(values: Sequence[int], *, prefix: str) -> List[FrameRange]:
    if len(values) % 2 != 0:
        raise ValueError(f"{prefix} blocks must contain START END pairs")
    blocks: List[FrameRange] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        blocks.append(FrameRange(name=f"{prefix}_{start}_{end}", start=start, end=end))
    return blocks


def _frame_mask(frame_ids: np.ndarray, frame_range: FrameRange) -> np.ndarray:
    return (frame_ids >= frame_range.start) & (frame_ids <= frame_range.end)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def _train_logistic(x_train: np.ndarray, y_train: np.ndarray, *, epochs: int, lr: float, l2: float) -> tuple[np.ndarray, float]:
    weights = np.zeros((x_train.shape[1],), dtype=np.float32)
    bias = 0.0
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    sample_weight = np.where(y_train > 0.5, len(y_train) / (2.0 * pos), len(y_train) / (2.0 * neg)).astype(np.float32)
    for _ in range(int(epochs)):
        probs = _sigmoid(x_train @ weights + bias)
        error = (probs - y_train) * sample_weight
        grad_w = (x_train.T @ error) / float(len(y_train)) + float(l2) * weights
        grad_b = float(error.mean())
        weights -= float(lr) * grad_w.astype(np.float32)
        bias -= float(lr) * grad_b
    return weights, float(bias)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty((len(scores),), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    pos_ranks = ranks[labels > 0.5]
    return float((pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = probs >= float(threshold)
    truth = labels > 0.5
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _feature_set(name: str) -> tuple[str, ...]:
    if name == "A_old16":
        return OLD16_FEATURES
    if name == "B_old16_temporal_count":
        return (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES)
    if name == "C_old16_temporal_count_age_only":
        return (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *AGE_ONLY_FEATURES)
    if name == "D_old16_temporal_count_oracle_track":
        return (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *AGE_ONLY_FEATURES, *ORACLE_ASSOCIATION_FEATURES)
    raise ValueError(name)


def _selected_threshold(
    *,
    probs: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    threshold_blocks: Sequence[FrameRange],
    validation_guard: FrameRange,
    thresholds: Sequence[float],
    precision_guard: float,
) -> tuple[float, str]:
    eligible: List[tuple[float, float]] = []
    for threshold in thresholds:
        block_metrics = [_metrics(probs[_frame_mask(frame_ids, block)], labels[_frame_mask(frame_ids, block)], float(threshold)) for block in threshold_blocks]
        if all(metric["precision"] >= float(precision_guard) for metric in block_metrics):
            guard_mask = _frame_mask(frame_ids, validation_guard)
            guard_metric = _metrics(probs[guard_mask], labels[guard_mask], float(threshold))
            if guard_metric["precision"] >= float(precision_guard):
                eligible.append((float(threshold), float(np.mean([metric["f1"] for metric in block_metrics]))))
    if eligible:
        selected, _score = max(eligible, key=lambda item: (item[1], -item[0]))
        return float(selected), "multi_block_precision_guard"
    return 0.80, "fallback_p0.80"


def _mean(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_candidate_rows(args.candidate_csv, frame_start=int(args.frame_start), frame_end=int(args.frame_end))
    if not rows:
        raise RuntimeError("No candidate rows selected")
    gt_a = load_mot_boxes(args.source_a_gt)
    gt_b = load_mot_boxes(args.source_b_gt)
    enriched_rows, timings = enrich_rows_with_gt_track(rows, gt_a, gt_b, gt_match_iou=float(args.gt_match_iou))

    train_range = FrameRange(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_guard = FrameRange(f"validation_guard_{args.validation_guard[0]}_{args.validation_guard[1]}", int(args.validation_guard[0]), int(args.validation_guard[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    all_blocks = [train_range, *threshold_blocks, validation_guard, *test_blocks]

    frame_ids = np.asarray([int(float(row["frame_id"])) for row in enriched_rows], dtype=np.int32)
    labels = np.asarray([float(row["label"]) for row in enriched_rows], dtype=np.float32)
    feature_names = (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *AGE_ONLY_FEATURES, *ORACLE_ASSOCIATION_FEATURES)
    feature_values = {name: np.asarray([float(row[name]) for row in enriched_rows], dtype=np.float32) for name in feature_names}

    sample_audit_rows: List[Dict[str, object]] = []
    for block in all_blocks:
        mask = _frame_mask(frame_ids, block)
        per_frame = [int(mask[frame_ids == frame_id].sum()) for frame_id in sorted(set(int(value) for value in frame_ids[mask].tolist()))]
        sample_audit_rows.append(
            {
                "split": block.name,
                "frame_start": block.start,
                "frame_end": block.end,
                "samples": int(mask.sum()),
                "positive": int(labels[mask].sum()),
                "positive_rate": _fmt(float(labels[mask].mean()) if mask.any() else 0.0),
                "mean_candidates_per_frame": _fmt(float(np.mean(per_frame)) if per_frame else 0.0),
            }
        )
    match_audit_rows: List[Dict[str, object]] = []
    for block in [FrameRange("overall", int(frame_ids.min()), int(frame_ids.max())), *all_blocks]:
        block_mask = _frame_mask(frame_ids, block)
        for label_value in (0, 1):
            label_mask = labels == float(label_value)
            rows_for_group = [row for row, keep in zip(enriched_rows, np.logical_and(block_mask, label_mask)) if bool(keep)]
            match_audit_rows.append(
                {
                    "split": block.name,
                    "label": int(label_value),
                    "samples": len(rows_for_group),
                    "local_gt_matched": sum(int(row["local_gt_track_id"]) >= 0 for row in rows_for_group),
                    "support_gt_matched": sum(int(row["support_gt_track_id"]) >= 0 for row in rows_for_group),
                    "both_gt_matched": sum(int(row["both_gt_matched"]) for row in rows_for_group),
                    "same_gt_track_id": sum(int(row["same_gt_track_id"]) for row in rows_for_group),
                }
            )

    feature_auc_rows: List[Dict[str, object]] = []
    for feature in (*AGE_ONLY_FEATURES, *ORACLE_ASSOCIATION_FEATURES):
        auc = _auc(feature_values[feature], labels)
        feature_auc_rows.append(
            {
                "split": "overall",
                "feature": feature,
                "n": int(len(labels)),
                "positive": int(labels.sum()),
                "auc": _fmt(auc),
                "best_auc": _fmt(max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")),
            }
        )
        for block in all_blocks:
            mask = _frame_mask(frame_ids, block)
            auc_b = _auc(feature_values[feature][mask], labels[mask])
            feature_auc_rows.append(
                {
                    "split": block.name,
                    "feature": feature,
                    "n": int(mask.sum()),
                    "positive": int(labels[mask].sum()),
                    "auc": _fmt(auc_b),
                    "best_auc": _fmt(max(auc_b, 1.0 - auc_b) if math.isfinite(auc_b) else float("nan")),
                }
            )

    model_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    probs_by_model: Dict[str, np.ndarray] = {}
    train_mask = _frame_mask(frame_ids, train_range)
    if not train_mask.any():
        raise RuntimeError("Train range contains no samples")
    for feature_set_name in (
        "A_old16",
        "B_old16_temporal_count",
        "C_old16_temporal_count_age_only",
        "D_old16_temporal_count_oracle_track",
    ):
        names = _feature_set(feature_set_name)
        x = np.asarray([[feature_values[name][idx] for name in names] for idx in range(len(enriched_rows))], dtype=np.float32)
        mean = x[train_mask].mean(axis=0)
        scale = np.maximum(x[train_mask].std(axis=0), 1e-6)
        x_scaled = (x - mean) / scale
        weights, bias = _train_logistic(
            x_scaled[train_mask],
            labels[train_mask],
            epochs=int(args.epochs),
            lr=float(args.lr),
            l2=float(args.l2),
        )
        probs = _sigmoid(x_scaled @ weights + bias)
        probs_by_model[feature_set_name] = probs
        selected_threshold, reason = _selected_threshold(
            probs=probs,
            labels=labels,
            frame_ids=frame_ids,
            threshold_blocks=threshold_blocks,
            validation_guard=validation_guard,
            thresholds=args.thresholds,
            precision_guard=float(args.precision_guard),
        )
        threshold_rows.append(
            {
                "feature_set": feature_set_name,
                "selected_threshold": _fmt(selected_threshold),
                "selection_reason": reason,
                "threshold_guard_pass": int(reason == "multi_block_precision_guard"),
            }
        )
        threshold_roles = [(selected_threshold, "selected")]
        if abs(float(selected_threshold) - 0.80) > 1e-9:
            threshold_roles.append((0.80, "fixed_p0.80"))
        for block in [*threshold_blocks, validation_guard, *test_blocks]:
            mask = _frame_mask(frame_ids, block)
            for threshold, role in threshold_roles:
                metric = _metrics(probs[mask], labels[mask], float(threshold))
                model_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "split": block.name,
                        "threshold": _fmt(threshold),
                        "threshold_role": role,
                        "selection_reason": reason,
                        "n": int(mask.sum()),
                        "positive": int(labels[mask].sum()),
                        "tp": int(metric["tp"]),
                        "fp": int(metric["fp"]),
                        "fn": int(metric["fn"]),
                        "precision": _fmt(metric["precision"]),
                        "recall": _fmt(metric["recall"]),
                        "f1": _fmt(metric["f1"]),
                    }
                )

    validation_blocks = [*threshold_blocks, validation_guard]
    b_threshold = float(next(row["selected_threshold"] for row in threshold_rows if row["feature_set"] == "B_old16_temporal_count"))
    c_threshold = float(next(row["selected_threshold"] for row in threshold_rows if row["feature_set"] == "C_old16_temporal_count_age_only"))
    d_threshold = float(next(row["selected_threshold"] for row in threshold_rows if row["feature_set"] == "D_old16_temporal_count_oracle_track"))
    b_metrics = [_metrics(probs_by_model["B_old16_temporal_count"][_frame_mask(frame_ids, block)], labels[_frame_mask(frame_ids, block)], b_threshold) for block in validation_blocks]
    c_metrics = [_metrics(probs_by_model["C_old16_temporal_count_age_only"][_frame_mask(frame_ids, block)], labels[_frame_mask(frame_ids, block)], c_threshold) for block in validation_blocks]
    d_metrics = [_metrics(probs_by_model["D_old16_temporal_count_oracle_track"][_frame_mask(frame_ids, block)], labels[_frame_mask(frame_ids, block)], d_threshold) for block in validation_blocks]
    primary_test = test_blocks[0]
    b_test = _metrics(probs_by_model["B_old16_temporal_count"][_frame_mask(frame_ids, primary_test)], labels[_frame_mask(frame_ids, primary_test)], b_threshold)
    c_test = _metrics(probs_by_model["C_old16_temporal_count_age_only"][_frame_mask(frame_ids, primary_test)], labels[_frame_mask(frame_ids, primary_test)], c_threshold)
    d_test = _metrics(probs_by_model["D_old16_temporal_count_oracle_track"][_frame_mask(frame_ids, primary_test)], labels[_frame_mask(frame_ids, primary_test)], d_threshold)

    age_feature_pass = False
    for feature in AGE_ONLY_FEATURES:
        overall = [row for row in feature_auc_rows if row["feature"] == feature and row["split"] == "overall" and row["best_auc"] != ""]
        val_values = [
            float(row["best_auc"])
            for row in feature_auc_rows
            if row["feature"] == feature and row["split"] in {block.name for block in validation_blocks} and row["best_auc"] != ""
        ]
        if overall and val_values and float(overall[0]["best_auc"]) >= float(args.success_feature_auc) and _mean(val_values) >= float(args.success_feature_auc):
            age_feature_pass = True
    threshold_pass = {row["feature_set"]: int(row["threshold_guard_pass"]) for row in threshold_rows}
    b_val_f1 = _mean([metric["f1"] for metric in b_metrics])
    c_val_f1 = _mean([metric["f1"] for metric in c_metrics])
    d_val_f1 = _mean([metric["f1"] for metric in d_metrics])
    b_val_precision = _mean([metric["precision"] for metric in b_metrics])
    c_val_precision = _mean([metric["precision"] for metric in c_metrics])
    d_val_precision = _mean([metric["precision"] for metric in d_metrics])
    c_full_pass = bool(
        age_feature_pass
        and threshold_pass.get("C_old16_temporal_count_age_only", 0) == 1
        and c_val_f1 >= b_val_f1 + float(args.success_f1_gain)
        and (b_val_precision - c_val_precision) <= float(args.precision_drop_max)
        and c_test["f1"] >= b_test["f1"]
        and c_test["precision"] >= b_test["precision"] - float(args.precision_drop_max)
    )
    d_partial_pass = bool(
        (not c_full_pass)
        and threshold_pass.get("D_old16_temporal_count_oracle_track", 0) == 1
        and d_val_f1 >= b_val_f1 + float(args.success_f1_gain)
        and (b_val_precision - d_val_precision) <= float(args.precision_drop_max)
        and d_test["f1"] >= b_test["f1"]
        and d_test["precision"] >= b_test["precision"] - float(args.precision_drop_max)
    )
    timings_np = np.asarray(timings, dtype=np.float64)
    latency_rows = [
        {
            "stage": "gt_track_feature_join",
            "samples": int(len(timings_np)),
            "mean_ms_per_candidate": _fmt(float(timings_np.mean()) if len(timings_np) else float("nan")),
            "p50_ms_per_candidate": _fmt(float(np.percentile(timings_np, 50)) if len(timings_np) else float("nan")),
            "p95_ms_per_candidate": _fmt(float(np.percentile(timings_np, 95)) if len(timings_np) else float("nan")),
            "max_ms_per_candidate": _fmt(float(timings_np.max()) if len(timings_np) else float("nan")),
        }
    ]

    _write_csv(output_dir / "gt_track_candidate_features.csv", enriched_rows, [
        "frame_id",
        "mode",
        "label",
        "local_index",
        "support_index",
        *OLD16_FEATURES,
        *TEMPORAL_COUNT_FEATURES,
        "local_gt_track_id",
        "support_gt_track_id",
        *AGE_ONLY_FEATURES,
        *ORACLE_ASSOCIATION_FEATURES,
        "local_box",
        "support_box",
    ])
    _write_csv(output_dir / "sample_audit.csv", sample_audit_rows, ["split", "frame_start", "frame_end", "samples", "positive", "positive_rate", "mean_candidates_per_frame"])
    _write_csv(output_dir / "gt_match_audit.csv", match_audit_rows, ["split", "label", "samples", "local_gt_matched", "support_gt_matched", "both_gt_matched", "same_gt_track_id"])
    _write_csv(output_dir / "gt_track_feature_auc.csv", feature_auc_rows, ["split", "feature", "n", "positive", "auc", "best_auc"])
    _write_csv(output_dir / "gt_track_threshold_selection.csv", threshold_rows, ["feature_set", "selected_threshold", "selection_reason", "threshold_guard_pass"])
    _write_csv(output_dir / "gt_track_logistic_metrics.csv", model_rows, ["feature_set", "split", "threshold", "threshold_role", "selection_reason", "n", "positive", "tp", "fp", "fn", "precision", "recall", "f1"])
    _write_csv(output_dir / "track_feature_latency.csv", latency_rows, ["stage", "samples", "mean_ms_per_candidate", "p50_ms_per_candidate", "p95_ms_per_candidate", "max_ms_per_candidate"])

    summary = {
        "candidate_csv": str(args.candidate_csv),
        "source_a_gt": str(args.source_a_gt),
        "source_b_gt": str(args.source_b_gt),
        "frame_range": [int(args.frame_start), int(args.frame_end)],
        "gt_match_iou": float(args.gt_match_iou),
        "feature_sets": {name: list(_feature_set(name)) for name in probs_by_model},
        "success": {
            "age_feature_pass": bool(age_feature_pass),
            "age_only_full_pass": bool(c_full_pass),
            "oracle_association_partial_pass": bool(d_partial_pass),
            "b_validation_mean_f1": _fmt(b_val_f1),
            "c_validation_mean_f1": _fmt(c_val_f1),
            "d_validation_mean_f1": _fmt(d_val_f1),
            "b_validation_mean_precision": _fmt(b_val_precision),
            "c_validation_mean_precision": _fmt(c_val_precision),
            "d_validation_mean_precision": _fmt(d_val_precision),
            "primary_test_block": primary_test.name,
            "b_primary_test_f1": _fmt(b_test["f1"]),
            "c_primary_test_f1": _fmt(c_test["f1"]),
            "d_primary_test_f1": _fmt(d_test["f1"]),
            "threshold_guard_pass": threshold_pass,
            "latency_p95_ms_per_candidate": latency_rows[0]["p95_ms_per_candidate"],
        },
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["success"], indent=2))


if __name__ == "__main__":
    main()
