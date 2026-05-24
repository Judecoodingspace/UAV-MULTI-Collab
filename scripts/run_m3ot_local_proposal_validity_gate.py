#!/usr/bin/env python3
"""Train and audit a local-only proposal-validity gate for M3OT candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from scripts.run_m3ot_gt_track_state_probe import (
    FrameRange,
    _auc,
    _frame_mask,
    _metrics,
    _sigmoid,
    _train_logistic,
)
from scripts.run_m3ot_view_relevance_predictor_probe import (
    _read_csv,
    _safe_float,
    _safe_int,
    add_non_gt_proxy_features,
    merge_candidate_and_audit_rows,
)


LOCAL_BASIC_FEATURES = (
    "local_score",
    "local_quality",
    "local_area",
    "local_aspect",
    "local_edge_distance",
)

STRICT_TRACKLET_FEATURES = (
    "local_score",
    "local_quality",
    "local_area",
    "local_aspect",
    "local_edge_distance",
    "local_only_track_age",
    "local_only_visibility_window",
    "local_only_score_mean",
    "local_only_score_std",
    "local_only_score_delta_rel",
    "local_only_area_delta_rel",
    "local_only_aspect_delta_rel",
    "local_only_iou_to_prev",
    "local_only_actual_span_frames",
)

LEAKY_REFERENCE_FEATURES = (
    "local_score",
    "local_quality",
    "tracklet_score_after",
    "tracklet_age",
    "tracklet_frame_gap",
    "temporal_count",
    "local_area",
    "local_aspect",
    "local_edge_distance",
    "local_tracklet_age",
    "tracklet_score_window_std",
    "local_window_actual_span_frames",
    "local_score_delta_rel",
)

FEATURE_SETS: Dict[str, tuple[str, ...]] = {
    "local_basic": (
        *LOCAL_BASIC_FEATURES,
    ),
    "leaky_reference_local_temporal": (
        *LEAKY_REFERENCE_FEATURES,
    ),
    "leaky_reference_local_temporal_context": (
        *LEAKY_REFERENCE_FEATURES,
        "frame_mode_candidate_count",
        "frame_mode_local_unique_count",
        "frame_mode_local_score_mean",
    ),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local proposal-validity gate probe for M3OT candidates.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--support-high-conf", type=float, default=0.50)
    parser.add_argument("--train-frames", type=int, nargs=2, default=[1, 200])
    parser.add_argument("--threshold-blocks", type=int, nargs="+", default=[201, 250, 251, 300])
    parser.add_argument("--validation-guard", type=int, nargs=2, default=[301, 400])
    parser.add_argument("--test-blocks", type=int, nargs="+", default=[401, 500, 501, 600])
    parser.add_argument("--threshold-min", type=float, default=0.50)
    parser.add_argument("--threshold-max", type=float, default=0.99)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--precision-guard", type=float, default=0.86)
    parser.add_argument("--auc-guard", type=float, default=0.72)
    parser.add_argument("--recall-guard", type=float, default=0.25)
    parser.add_argument("--local-track-ious", type=float, nargs="+", default=[0.10, 0.30, 0.50])
    parser.add_argument("--local-track-window", type=int, default=5)
    parser.add_argument("--local-track-max-gap", type=int, default=5)
    parser.add_argument("--local-track-center-dist-diag-factor", type=float, default=0.0)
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


def _threshold_grid(min_value: float, max_value: float, step: float) -> List[float]:
    if step <= 0.0:
        raise ValueError("threshold step must be positive")
    values: List[float] = []
    current = float(min_value)
    while current <= float(max_value) + 1.0e-9:
        values.append(round(current, 6))
        current += float(step)
    return values


def _box_values(row: Mapping[str, object]) -> tuple[float, float, float, float]:
    text = str(row.get("local_box", ""))
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) == 4:
        try:
            return tuple(float(part) for part in parts)  # type: ignore[return-value]
        except ValueError:
            pass
    return 0.0, 0.0, 0.0, 0.0


def _box_area_from_xyxy(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_aspect_from_xyxy(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) / max(max(0.0, y2 - y1), 1.0e-6)


def _box_diag_from_xyxy(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def _box_center_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a]
    bx1, by1, bx2, by2 = [float(value) for value in b]
    return math.hypot(0.5 * (ax1 + ax2) - 0.5 * (bx1 + bx2), 0.5 * (ay1 + ay2) - 0.5 * (by1 + by2))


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
    union = _box_area_from_xyxy(a) + _box_area_from_xyxy(b) - inter
    return inter / union if union > 0.0 else 0.0


def _rel_delta(current: float, previous: float) -> float:
    return (float(current) - float(previous)) / max(abs(float(previous)), 1.0e-6)


def dedupe_local_candidates(rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    """Return one row per local proposal.

    The promotion CSV is pair-level: the same local proposal can appear with
    multiple support proposals. A deployable local-validity gate must run before
    support matching, so its primary evaluation is local-proposal level.
    """

    by_key: Dict[tuple[int, int], Dict[str, object]] = {}
    for row in rows:
        key = (_safe_int(row.get("frame_id")), _safe_int(row.get("local_index")))
        if key not in by_key:
            by_key[key] = dict(row)
            continue
        old_label = _safe_int(by_key[key].get("local_valid"))
        new_label = _safe_int(row.get("local_valid"))
        if old_label != new_label:
            raise RuntimeError(f"Conflicting local_valid labels for local candidate {key}: {old_label} vs {new_label}")
    return [by_key[key] for key in sorted(by_key)]


def _tracklet_feature_set_name(iou_thres: float) -> str:
    return f"strict_local_tracklet_iou{int(round(float(iou_thres) * 100)):03d}"


def _strict_tracklet_features_for_iou(iou_thres: float) -> tuple[str, ...]:
    prefix = _tracklet_feature_set_name(iou_thres)
    return tuple(
        feature if feature in LOCAL_BASIC_FEATURES else f"{prefix}_{feature}"
        for feature in STRICT_TRACKLET_FEATURES
    )


def _track_state_snapshot(track: Mapping[str, object], *, frame_id: int, window: int) -> List[Dict[str, object]]:
    min_frame = int(frame_id) - max(0, int(window)) + 1
    return [item for item in track["history"] if _safe_int(item.get("frame_id")) >= min_frame]  # type: ignore[index]


def add_strict_local_tracklet_features(
    rows: Sequence[Mapping[str, object]],
    *,
    iou_thres: float,
    max_gap: int,
    window: int,
    center_dist_diag_factor: float = 0.0,
) -> tuple[List[Dict[str, object]], float]:
    """Add source1-only local temporal features.

    These features are computed before support matching. They use only local
    candidate boxes/scores and frame order.
    """

    t0 = time.perf_counter()
    prefix = _tracklet_feature_set_name(iou_thres)
    out = [dict(row) for row in rows]
    tracks: List[Dict[str, object]] = []
    next_track_id = 1

    for row in sorted(out, key=lambda item: (_safe_int(item.get("frame_id")), _safe_int(item.get("local_index")))):
        frame_id = _safe_int(row.get("frame_id"))
        box = _box_values(row)
        score = _safe_float(row.get("local_score"))
        area = _safe_float(row.get("local_area"))
        aspect = _safe_float(row.get("local_aspect"))
        if area <= 0.0:
            area = _box_area_from_xyxy(box)
        if aspect <= 0.0:
            aspect = _box_aspect_from_xyxy(box)

        best_track: Dict[str, object] | None = None
        best_iou = 0.0
        best_center_ok = False
        for track in tracks:
            last_frame = _safe_int(track.get("last_frame_id"))
            gap = frame_id - last_frame
            if gap <= 0 or gap > int(max_gap):
                continue
            last_box = track["last_box"]  # type: ignore[index]
            iou = _iou_xyxy(box, last_box)  # type: ignore[arg-type]
            center_ok = False
            if float(center_dist_diag_factor) > 0.0:
                max_dist = float(center_dist_diag_factor) * max(_box_diag_from_xyxy(box), _box_diag_from_xyxy(last_box), 1.0)  # type: ignore[arg-type]
                center_ok = _box_center_distance(box, last_box) <= max_dist  # type: ignore[arg-type]
            if iou >= float(iou_thres) or center_ok:
                score_for_match = iou if iou >= float(iou_thres) else 1.0e-6
                if best_track is None or score_for_match > best_iou:
                    best_track = track
                    best_iou = float(iou)
                    best_center_ok = bool(center_ok)

        if best_track is None:
            track = {
                "track_id": next_track_id,
                "last_frame_id": frame_id,
                "last_box": box,
                "history": [],
            }
            tracks.append(track)
            next_track_id += 1
            prev_score = score
            prev_area = area
            prev_aspect = aspect
            prev_iou = 0.0
        else:
            track = best_track
            history = track["history"]  # type: ignore[index]
            previous = history[-1] if history else {}
            prev_score = _safe_float(previous.get("score"), score)
            prev_area = _safe_float(previous.get("area"), area)
            prev_aspect = _safe_float(previous.get("aspect"), aspect)
            prev_iou = best_iou

        history = track["history"]  # type: ignore[index]
        item = {
            "frame_id": frame_id,
            "box": box,
            "score": score,
            "area": area,
            "aspect": aspect,
            "matched_by_center": int(best_center_ok),
        }
        history.append(item)
        track["last_frame_id"] = frame_id
        track["last_box"] = box

        window_items = _track_state_snapshot(track, frame_id=frame_id, window=int(window))
        scores = np.asarray([_safe_float(value.get("score")) for value in window_items], dtype=np.float32)
        first_frame = min(_safe_int(value.get("frame_id")) for value in window_items) if window_items else frame_id
        row[f"{prefix}_local_only_track_id"] = int(track["track_id"])
        row[f"{prefix}_local_only_track_age"] = int(len(history))
        row[f"{prefix}_local_only_visibility_window"] = int(len(window_items))
        row[f"{prefix}_local_only_score_mean"] = float(scores.mean()) if len(scores) else score
        row[f"{prefix}_local_only_score_std"] = float(scores.std()) if len(scores) else 0.0
        row[f"{prefix}_local_only_score_delta_rel"] = _rel_delta(score, prev_score)
        row[f"{prefix}_local_only_area_delta_rel"] = _rel_delta(area, prev_area)
        row[f"{prefix}_local_only_aspect_delta_rel"] = _rel_delta(aspect, prev_aspect)
        row[f"{prefix}_local_only_iou_to_prev"] = float(prev_iou)
        row[f"{prefix}_local_only_actual_span_frames"] = int(frame_id - first_frame)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_frame = elapsed_ms / max(len({(_safe_int(row.get("frame_id"))) for row in out}), 1)
    return out, float(per_frame)


def _available_feature_set(rows: Sequence[Mapping[str, object]], feature_set: Sequence[str]) -> tuple[str, ...]:
    if not rows:
        return tuple()
    keys = set(rows[0].keys())
    return tuple(name for name in feature_set if name in keys)


def _matrix(rows: Sequence[Mapping[str, object]], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray([[_safe_float(row.get(name)) for name in feature_names] for row in rows], dtype=np.float32)


def _labels(rows: Sequence[Mapping[str, object]], name: str = "local_valid") -> np.ndarray:
    return np.asarray([_safe_float(row.get(name)) for row in rows], dtype=np.float32)


def _fit_local_model(
    rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
    train_range: FrameRange,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels = _labels(rows)
    train_mask = _frame_mask(frame_ids, train_range)
    if int(train_mask.sum()) == 0:
        raise RuntimeError(f"No training rows in {train_range.name}")
    if len(np.unique(labels[train_mask])) < 2:
        raise RuntimeError(f"Only one local_valid class in {train_range.name}")
    x = _matrix(rows, feature_names)
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    x_std = (x - mean) / std
    weights, bias = _train_logistic(x_std[train_mask], labels[train_mask], epochs=epochs, lr=lr, l2=l2)
    return _sigmoid(x_std @ weights + bias).astype(np.float32), labels


def _select_guarded_threshold(
    *,
    probs: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    threshold_blocks: Sequence[FrameRange],
    validation_guard: FrameRange,
    thresholds: Sequence[float],
    precision_guard: float,
) -> tuple[float, str, List[Dict[str, object]]]:
    candidates: List[tuple[float, float, float]] = []
    rows: List[Dict[str, object]] = []
    guard_blocks = [*threshold_blocks, validation_guard]
    for threshold in thresholds:
        block_metrics = []
        for block in guard_blocks:
            mask = _frame_mask(frame_ids, block)
            metric = _metrics(probs[mask], labels[mask], float(threshold)) if mask.any() else {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
            block_metrics.append(metric)
            rows.append(
                {
                    "threshold": _fmt(float(threshold)),
                    "split": block.name,
                    "tp": int(metric["tp"]),
                    "fp": int(metric["fp"]),
                    "fn": int(metric["fn"]),
                    "predicted_positive": int(metric["tp"] + metric["fp"]),
                    "precision": _fmt(float(metric["precision"])),
                    "recall": _fmt(float(metric["recall"])),
                    "f1": _fmt(float(metric["f1"])),
                }
            )
        if all(metric["precision"] >= float(precision_guard) and (metric["tp"] + metric["fp"]) > 0 for metric in block_metrics):
            candidates.append(
                (
                    float(threshold),
                    float(np.mean([metric["f1"] for metric in block_metrics])),
                    float(np.mean([metric["recall"] for metric in block_metrics])),
                )
            )
    if not candidates:
        return 0.99, "no_threshold_passed_precision_guard", rows
    selected, _mean_f1, _mean_recall = max(candidates, key=lambda item: (item[1], item[2], -item[0]))
    return float(selected), "multi_block_precision_guard", rows


def _evaluate(
    *,
    rows: Sequence[Mapping[str, object]],
    probs: np.ndarray,
    labels: np.ndarray,
    blocks: Sequence[FrameRange],
    threshold: float,
    extra: Mapping[str, object],
) -> List[Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    out: List[Dict[str, object]] = []
    for block in blocks:
        mask = _frame_mask(frame_ids, block)
        metric = _metrics(probs[mask], labels[mask], threshold) if mask.any() else {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        auc = _auc(probs[mask], labels[mask]) if mask.any() else float("nan")
        out.append(
            {
                **extra,
                "split": block.name,
                "frame_start": block.start,
                "frame_end": block.end,
                "n": int(mask.sum()),
                "positive": int(labels[mask].sum()) if mask.any() else 0,
                "positive_rate": _fmt(float(labels[mask].mean()) if mask.any() else 0.0),
                "auc": _fmt(auc),
                "threshold": _fmt(float(threshold)),
                "tp": int(metric["tp"]),
                "fp": int(metric["fp"]),
                "fn": int(metric["fn"]),
                "predicted_positive": int(metric["tp"] + metric["fp"]),
                "pass_rate": _fmt(float((probs[mask] >= threshold).mean()) if mask.any() else 0.0),
                "precision": _fmt(float(metric["precision"])),
                "recall": _fmt(float(metric["recall"])),
                "f1": _fmt(float(metric["f1"])),
            }
        )
    return out


def _feature_auc_rows(
    rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
    blocks: Sequence[FrameRange],
    *,
    row_scope: str,
    feature_set: str,
) -> List[Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels = _labels(rows)
    out: List[Dict[str, object]] = []
    for feature in feature_names:
        values = _labels(rows, feature)
        for block in blocks:
            mask = _frame_mask(frame_ids, block)
            auc = _auc(values[mask], labels[mask]) if mask.any() else float("nan")
            out.append(
                {
                    "row_scope": row_scope,
                    "feature_set": feature_set,
                    "feature": feature,
                    "split": block.name,
                    "n": int(mask.sum()),
                    "positive": int(labels[mask].sum()) if mask.any() else 0,
                    "auc": _fmt(auc),
                    "best_auc": _fmt(max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")),
                }
            )
    return out


def _passes_auc_guard(metric_rows: Sequence[Mapping[str, object]], *, row_scope: str, feature_set: str, auc_guard: float) -> int:
    needed = {"validation_guard_301_400", "test_401_500"}
    values = {
        str(row["split"]): _safe_float(row.get("auc"), float("nan"))
        for row in metric_rows
        if row.get("row_scope") == row_scope and row.get("feature_set") == feature_set and str(row.get("split")) in needed
    }
    return int(all(math.isfinite(values.get(split, float("nan"))) and values[split] >= float(auc_guard) for split in needed))


def _passes_recall_guard(
    metric_rows: Sequence[Mapping[str, object]],
    *,
    row_scope: str,
    feature_set: str,
    recall_guard: float,
) -> int:
    needed = {"validation_guard_301_400", "test_401_500"}
    values = {
        str(row["split"]): _safe_float(row.get("recall"), float("nan"))
        for row in metric_rows
        if row.get("row_scope") == row_scope and row.get("feature_set") == feature_set and str(row.get("split")) in needed
    }
    return int(all(math.isfinite(values.get(split, float("nan"))) and values[split] >= float(recall_guard) for split in needed))


def _feature_kind(feature_set_name: str) -> str:
    if feature_set_name.startswith("strict_local_tracklet"):
        return "strict_source1_only"
    if feature_set_name.startswith("leaky_reference"):
        return "leaky_reference"
    return "local_basic"


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows = _read_csv(args.candidate_csv, frame_start=args.frame_start, frame_end=args.frame_end)
    audit_rows = _read_csv(args.audit_csv, frame_start=args.frame_start, frame_end=args.frame_end)
    pair_rows = add_non_gt_proxy_features(
        merge_candidate_and_audit_rows(candidate_rows, audit_rows),
        support_high_conf=float(args.support_high_conf),
    )
    local_rows = dedupe_local_candidates(pair_rows)
    if not local_rows:
        raise RuntimeError("No local candidates selected")
    strict_feature_timing_rows: List[Dict[str, object]] = []
    for iou_thres in args.local_track_ious:
        local_rows, per_frame_ms = add_strict_local_tracklet_features(
            local_rows,
            iou_thres=float(iou_thres),
            max_gap=int(args.local_track_max_gap),
            window=int(args.local_track_window),
            center_dist_diag_factor=float(args.local_track_center_dist_diag_factor),
        )
        strict_feature_timing_rows.append(
            {
                "feature_set": _tracklet_feature_set_name(float(iou_thres)),
                "local_track_iou": _fmt(float(iou_thres)),
                "local_track_max_gap": int(args.local_track_max_gap),
                "local_track_window": int(args.local_track_window),
                "feature_time_ms_per_frame": _fmt(float(per_frame_ms)),
            }
        )

    train_range = FrameRange(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_guard = FrameRange(f"validation_guard_{args.validation_guard[0]}_{args.validation_guard[1]}", int(args.validation_guard[0]), int(args.validation_guard[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    overall = FrameRange("overall", int(args.frame_start), int(args.frame_end))
    eval_blocks = [overall, train_range, *threshold_blocks, validation_guard, *test_blocks]
    threshold_grid = _threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    model_metric_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    feature_auc_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    local_score_rows: List[Dict[str, object]] = []

    selected_model: tuple[str, float, np.ndarray] | None = None
    dynamic_feature_sets = dict(FEATURE_SETS)
    for iou_thres in args.local_track_ious:
        dynamic_feature_sets[_tracklet_feature_set_name(float(iou_thres))] = _strict_tracklet_features_for_iou(float(iou_thres))

    for row_scope, rows in (("local_candidate", local_rows), ("pair_compat", pair_rows)):
        frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
        for feature_set_name, requested_features in dynamic_feature_sets.items():
            if row_scope == "pair_compat" and feature_set_name.startswith("strict_local_tracklet"):
                continue
            feature_names = _available_feature_set(rows, requested_features)
            if not feature_names:
                continue
            feature_auc_rows.extend(
                _feature_auc_rows(
                    rows,
                    feature_names,
                    eval_blocks,
                    row_scope=row_scope,
                    feature_set=feature_set_name,
                )
            )
            probs, labels = _fit_local_model(
                rows,
                feature_names,
                train_range,
                epochs=int(args.epochs),
                lr=float(args.lr),
                l2=float(args.l2),
            )
            selected_threshold, selection_rule, threshold_audit = _select_guarded_threshold(
                probs=probs,
                labels=labels,
                frame_ids=frame_ids,
                threshold_blocks=threshold_blocks,
                validation_guard=validation_guard,
                thresholds=threshold_grid,
                precision_guard=float(args.precision_guard),
            )
            for item in threshold_audit:
                threshold_rows.append(
                    {
                        "row_scope": row_scope,
                        "feature_set": feature_set_name,
                        "selection_rule": selection_rule,
                        "selected_threshold": _fmt(selected_threshold),
                        "precision_guard": _fmt(float(args.precision_guard)),
                        **item,
                    }
                )
            model_rows = _evaluate(
                rows=rows,
                probs=probs,
                labels=labels,
                blocks=eval_blocks,
                threshold=selected_threshold,
                extra={
                    "row_scope": row_scope,
                    "feature_kind": _feature_kind(feature_set_name),
                    "feature_set": feature_set_name,
                    "feature_count": len(feature_names),
                    "selection_rule": selection_rule,
                    "threshold_guard_pass": int(selection_rule == "multi_block_precision_guard"),
                },
            )
            model_metric_rows.extend(model_rows)
            auc_guard_pass = _passes_auc_guard(model_rows, row_scope=row_scope, feature_set=feature_set_name, auc_guard=float(args.auc_guard))
            recall_guard_pass = _passes_recall_guard(model_rows, row_scope=row_scope, feature_set=feature_set_name, recall_guard=float(args.recall_guard))
            threshold_guard_pass = int(selection_rule == "multi_block_precision_guard")
            validation_row = next(row for row in model_rows if row["split"] == validation_guard.name)
            test_401_row = next(row for row in model_rows if row["split"] == "test_401_500")
            test_501_row = next(row for row in model_rows if row["split"] == "test_501_600")
            pass_all = int(
                row_scope == "local_candidate"
                and feature_set_name.startswith("strict_local_tracklet")
                and auc_guard_pass
                and threshold_guard_pass
                and recall_guard_pass
            )
            summary_rows.append(
                {
                    "row_scope": row_scope,
                    "feature_kind": _feature_kind(feature_set_name),
                    "feature_set": feature_set_name,
                    "feature_count": len(feature_names),
                    "selected_threshold": _fmt(selected_threshold),
                    "selection_rule": selection_rule,
                    "threshold_guard_pass": threshold_guard_pass,
                    "auc_guard_pass": auc_guard_pass,
                    "recall_guard_pass": recall_guard_pass,
                    "experiment_pass": pass_all,
                    "validation_auc": validation_row["auc"],
                    "validation_precision": validation_row["precision"],
                    "validation_recall": validation_row["recall"],
                    "validation_f1": validation_row["f1"],
                    "test_401_500_auc": test_401_row["auc"],
                    "test_401_500_precision": test_401_row["precision"],
                    "test_401_500_recall": test_401_row["recall"],
                    "test_401_500_f1": test_401_row["f1"],
                    "test_501_600_auc": test_501_row["auc"],
                    "test_501_600_precision": test_501_row["precision"],
                    "test_501_600_recall": test_501_row["recall"],
                    "test_501_600_f1": test_501_row["f1"],
                }
            )
            if pass_all and selected_model is None:
                selected_model = (feature_set_name, selected_threshold, probs)
            elif pass_all and selected_model is not None:
                old_name, old_threshold, old_probs = selected_model
                old_summary = next(
                    row
                    for row in summary_rows
                    if row["row_scope"] == "local_candidate" and row["feature_set"] == old_name
                )
                current_val_f1 = _safe_float(validation_row.get("f1"))
                old_val_f1 = _safe_float(old_summary.get("validation_f1"))
                if current_val_f1 > old_val_f1:
                    selected_model = (feature_set_name, selected_threshold, probs)

    if selected_model is None:
        selected_summary = {"selected_feature_set": "", "selected_threshold": "", "experiment_pass": 0}
    else:
        feature_set_name, selected_threshold, probs = selected_model
        selected_summary = {
            "selected_feature_set": feature_set_name,
            "selected_threshold": _fmt(float(selected_threshold)),
            "experiment_pass": 1,
        }
        for row, prob in zip(local_rows, probs):
            local_score_rows.append(
                {
                    "frame_id": _safe_int(row.get("frame_id")),
                    "local_index": _safe_int(row.get("local_index")),
                    "local_valid": _safe_int(row.get("local_valid")),
                    "label": _safe_int(row.get("label")),
                    "local_validity_score": _fmt(float(prob)),
                    "local_validity_gate_pass": int(float(prob) >= float(selected_threshold)),
                    "local_score": _fmt(_safe_float(row.get("local_score"))),
                    "local_aspect": _fmt(_safe_float(row.get("local_aspect"))),
                    "temporal_count": _fmt(_safe_float(row.get("temporal_count"))),
                }
            )

    _write_csv(
        output_dir / "strict_local_feature_auc.csv",
        feature_auc_rows,
        ["row_scope", "feature_set", "feature", "split", "n", "positive", "auc", "best_auc"],
    )
    _write_csv(
        output_dir / "strict_local_model_metrics.csv",
        model_metric_rows,
        [
            "row_scope",
            "feature_kind",
            "feature_set",
            "feature_count",
            "selection_rule",
            "threshold_guard_pass",
            "split",
            "frame_start",
            "frame_end",
            "n",
            "positive",
            "positive_rate",
            "auc",
            "threshold",
            "tp",
            "fp",
            "fn",
            "predicted_positive",
            "pass_rate",
            "precision",
            "recall",
            "f1",
        ],
    )
    _write_csv(
        output_dir / "strict_local_threshold_audit.csv",
        threshold_rows,
        [
            "row_scope",
            "feature_set",
            "selection_rule",
            "selected_threshold",
            "precision_guard",
            "threshold",
            "split",
            "tp",
            "fp",
            "fn",
            "predicted_positive",
            "precision",
            "recall",
            "f1",
        ],
    )
    _write_csv(
        output_dir / "strict_local_gate_summary.csv",
        summary_rows,
        [
            "row_scope",
            "feature_kind",
            "feature_set",
            "feature_count",
            "selected_threshold",
            "selection_rule",
            "threshold_guard_pass",
            "auc_guard_pass",
            "recall_guard_pass",
            "experiment_pass",
            "validation_auc",
            "validation_precision",
            "validation_recall",
            "validation_f1",
            "test_401_500_auc",
            "test_401_500_precision",
            "test_401_500_recall",
            "test_401_500_f1",
            "test_501_600_auc",
            "test_501_600_precision",
            "test_501_600_recall",
            "test_501_600_f1",
        ],
    )
    _write_csv(
        output_dir / "strict_local_candidate_features.csv",
        local_rows,
        sorted({key for row in local_rows for key in row.keys()}),
    )
    _write_csv(
        output_dir / "local_validity_scores.csv",
        local_score_rows,
        [
            "frame_id",
            "local_index",
            "local_valid",
            "label",
            "local_validity_score",
            "local_validity_gate_pass",
            "local_score",
            "local_aspect",
            "temporal_count",
        ],
    )
    leakage_rows = [
        row
        for row in summary_rows
        if row["row_scope"] == "local_candidate" and row["feature_kind"] in {"strict_source1_only", "leaky_reference", "local_basic"}
    ]
    _write_csv(
        output_dir / "leakage_comparison_summary.csv",
        leakage_rows,
        [
            "feature_kind",
            "feature_set",
            "selected_threshold",
            "threshold_guard_pass",
            "auc_guard_pass",
            "recall_guard_pass",
            "experiment_pass",
            "validation_auc",
            "validation_precision",
            "validation_recall",
            "validation_f1",
            "test_401_500_auc",
            "test_401_500_precision",
            "test_401_500_recall",
            "test_401_500_f1",
            "test_501_600_auc",
            "test_501_600_precision",
            "test_501_600_recall",
            "test_501_600_f1",
        ],
    )
    _write_csv(
        output_dir / "strict_local_feature_timing.csv",
        strict_feature_timing_rows,
        ["feature_set", "local_track_iou", "local_track_max_gap", "local_track_window", "feature_time_ms_per_frame"],
    )
    _write_csv(
        output_dir / "selected_gate_summary.csv",
        [selected_summary],
        ["selected_feature_set", "selected_threshold", "experiment_pass"],
    )

    metadata = {
        "experiment_id": "exp_20260525_002_strict_local_validity_gate",
        "candidate_csv": str(args.candidate_csv),
        "audit_csv": str(args.audit_csv),
        "output_dir": str(output_dir),
        "pair_rows": len(pair_rows),
        "local_candidate_rows": len(local_rows),
        "feature_sets": {name: list(features) for name, features in dynamic_feature_sets.items()},
        "train_frames": args.train_frames,
        "threshold_blocks": args.threshold_blocks,
        "validation_guard": args.validation_guard,
        "test_blocks": args.test_blocks,
        "precision_guard": float(args.precision_guard),
        "auc_guard": float(args.auc_guard),
        "recall_guard": float(args.recall_guard),
        "local_track_ious": [float(value) for value in args.local_track_ious],
        "local_track_window": int(args.local_track_window),
        "local_track_max_gap": int(args.local_track_max_gap),
        "local_track_center_dist_diag_factor": float(args.local_track_center_dist_diag_factor),
        **selected_summary,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "local_candidate_rows": len(local_rows), **selected_summary}, indent=2))


if __name__ == "__main__":
    main()
