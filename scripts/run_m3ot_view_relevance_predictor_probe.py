#!/usr/bin/env python3
"""Probe lightweight non-GT predictors for M3OT view relevance gates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from scripts.run_m3ot_gt_track_state_probe import (
    FrameRange,
    OLD16_FEATURES,
    TEMPORAL_COUNT_FEATURES,
    _auc,
    _frame_mask,
    _metrics,
    _selected_threshold,
    _sigmoid,
    _train_logistic,
    parse_box,
)


ORACLE_FEATURES = (
    "local_valid",
    "target_visible_in_support",
    "support_detected_same_track",
)

PREDICTOR_TARGETS = (
    ("local_validity_score", "local_valid"),
    ("view_relevance_score", "target_visible_in_support"),
    ("support_match_score", "support_detected_same_track"),
    ("support_relevant_score", "support_relevant"),
)

DERIVED_PROXY_FEATURES = (
    "frame_mode_candidate_count",
    "frame_mode_local_unique_count",
    "frame_mode_support_unique_count",
    "frame_mode_support_high_conf_count",
    "frame_mode_support_score_mean",
    "frame_mode_support_score_max",
    "frame_mode_support_score_std",
    "frame_mode_local_score_mean",
    "support_score_rank_desc",
    "support_score_quantile",
    "score_gap_support_minus_local",
    "abs_area_delta_rel",
    "abs_aspect_delta_rel",
    "min_edge_distance",
)

OPTIONAL_PROXY_FEATURES = (
    "local_tracklet_age",
    "support_visibility",
    "tracklet_score_window_std",
    "reid_similarity_window_mean",
    "window_actual_span_frames",
    "local_window_actual_span_frames",
    "support_window_actual_span_frames",
    "local_score_delta_rel",
    "support_score_delta_rel",
    "reid_similarity_delta_rel",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe whether lightweight non-GT features can predict M3OT support relevance."
    )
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
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.50, 0.60, 0.70, 0.80, 0.90])
    parser.add_argument("--precision-guard", type=float, default=0.86)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.01)
    return parser.parse_args()


def _fmt(value: float) -> str:
    if not math.isfinite(float(value)):
        return ""
    return f"{float(value):.6f}"


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return float(default)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _safe_int(value: object, default: int = 0) -> int:
    return int(round(_safe_float(value, float(default))))


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _read_csv(path: Path, *, frame_start: int, frame_end: int) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    selected = [
        row
        for row in rows
        if int(float(row["frame_id"])) >= int(frame_start) and int(float(row["frame_id"])) <= int(frame_end)
    ]
    selected.sort(key=_join_key)
    return selected


def _join_key(row: Mapping[str, object]) -> tuple[int, str, int, int]:
    return (
        _safe_int(row.get("frame_id")),
        str(row.get("mode", "")),
        _safe_int(row.get("local_index")),
        _safe_int(row.get("support_index")),
    )


def merge_candidate_and_audit_rows(
    candidate_rows: Sequence[Mapping[str, str]],
    audit_rows: Sequence[Mapping[str, str]],
) -> List[Dict[str, object]]:
    audit_by_key = {_join_key(row): row for row in audit_rows}
    merged: List[Dict[str, object]] = []
    missing: List[tuple[int, str, int, int]] = []
    for row in candidate_rows:
        key = _join_key(row)
        audit = audit_by_key.get(key)
        if audit is None:
            missing.append(key)
            continue
        item: Dict[str, object] = dict(row)
        for name in (
            "local_valid",
            "target_visible_in_support",
            "support_detected_same_track",
            "support_relevant",
            "support_gt_matched",
            "support_high_conf",
            "high_conf_support_noise",
            "false_local_with_support_evidence",
            "frame_target_track_count",
            "frame_support_track_count",
            "frame_shared_track_count",
        ):
            item[name] = _safe_int(audit.get(name))
        merged.append(item)
    if missing:
        preview = ", ".join(str(key) for key in missing[:5])
        raise RuntimeError(f"Missing audit rows for {len(missing)} candidate rows; first keys: {preview}")
    return merged


def _box_area_aspect(box_text: object) -> tuple[float, float]:
    try:
        x1, y1, x2, y2 = parse_box(str(box_text))
    except Exception:
        return 0.0, 0.0
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return w * h, w / max(h, 1.0e-6)


def add_non_gt_proxy_features(
    rows: Sequence[Mapping[str, object]],
    *,
    support_high_conf: float,
) -> List[Dict[str, object]]:
    by_frame_mode: Dict[tuple[int, str], List[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        by_frame_mode[(_safe_int(row.get("frame_id")), str(row.get("mode", "")))].append(row)

    frame_stats: Dict[tuple[int, str], Dict[str, float]] = {}
    rank_by_key: Dict[tuple[int, str, int, int], tuple[int, float]] = {}
    for key, group in by_frame_mode.items():
        support_scores = np.asarray([_safe_float(row.get("support_score")) for row in group], dtype=np.float32)
        local_scores = np.asarray([_safe_float(row.get("local_score")) for row in group], dtype=np.float32)
        support_unique = {_safe_int(row.get("support_index")) for row in group}
        local_unique = {_safe_int(row.get("local_index")) for row in group}
        frame_stats[key] = {
            "frame_mode_candidate_count": float(len(group)),
            "frame_mode_local_unique_count": float(len(local_unique)),
            "frame_mode_support_unique_count": float(len(support_unique)),
            "frame_mode_support_high_conf_count": float((support_scores >= float(support_high_conf)).sum()),
            "frame_mode_support_score_mean": float(support_scores.mean()) if len(support_scores) else 0.0,
            "frame_mode_support_score_max": float(support_scores.max()) if len(support_scores) else 0.0,
            "frame_mode_support_score_std": float(support_scores.std()) if len(support_scores) else 0.0,
            "frame_mode_local_score_mean": float(local_scores.mean()) if len(local_scores) else 0.0,
        }
        ordered = sorted(group, key=lambda row: _safe_float(row.get("support_score")), reverse=True)
        denom = max(len(ordered) - 1, 1)
        for rank, row in enumerate(ordered, start=1):
            quantile = 1.0 - ((rank - 1) / denom)
            rank_by_key[_join_key(row)] = (rank, quantile)

    enriched: List[Dict[str, object]] = []
    for row in rows:
        item: Dict[str, object] = dict(row)
        stats = frame_stats[(_safe_int(row.get("frame_id")), str(row.get("mode", "")))]
        item.update(stats)
        rank, quantile = rank_by_key[_join_key(row)]
        item["support_score_rank_desc"] = float(rank)
        item["support_score_quantile"] = float(quantile)
        item["score_gap_support_minus_local"] = _safe_float(row.get("support_score")) - _safe_float(row.get("local_score"))

        local_area = _safe_float(row.get("local_area"))
        local_aspect = _safe_float(row.get("local_aspect"))
        support_area = _safe_float(row.get("support_area"))
        support_aspect = _safe_float(row.get("support_aspect"))
        if local_area <= 0.0 or support_area <= 0.0:
            local_area, local_aspect = _box_area_aspect(row.get("local_box"))
            support_area, support_aspect = _box_area_aspect(row.get("support_box"))
        item["abs_area_delta_rel"] = abs(support_area - local_area) / max(abs(local_area), 1.0e-6)
        item["abs_aspect_delta_rel"] = abs(support_aspect - local_aspect) / max(abs(local_aspect), 1.0e-6)
        item["min_edge_distance"] = min(_safe_float(row.get("local_edge_distance")), _safe_float(row.get("support_edge_distance")))
        enriched.append(item)
    return enriched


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


def _available_features(rows: Sequence[Mapping[str, object]], names: Iterable[str]) -> tuple[str, ...]:
    if not rows:
        return tuple()
    keys = set(rows[0].keys())
    return tuple(name for name in names if name in keys)


def _matrix(rows: Sequence[Mapping[str, object]], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[_safe_float(row.get(name)) for name in feature_names] for row in rows],
        dtype=np.float32,
    )


def _labels(rows: Sequence[Mapping[str, object]], name: str) -> np.ndarray:
    return np.asarray([_safe_float(row.get(name)) for row in rows], dtype=np.float32)


def _standardize_fit(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    return (x - mean) / std, mean, std


def _fit_probs(
    rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
    target_name: str,
    train_range: FrameRange,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    y = _labels(rows, target_name)
    train_mask = _frame_mask(frame_ids, train_range)
    if int(train_mask.sum()) == 0:
        raise RuntimeError(f"No training rows in {train_range.name}")
    if len(np.unique(y[train_mask])) < 2:
        raise RuntimeError(f"Target {target_name} has only one class in {train_range.name}")
    x = _matrix(rows, feature_names)
    x_std, mean, std = _standardize_fit(x, train_mask)
    weights, bias = _train_logistic(x_std[train_mask], y[train_mask], epochs=epochs, lr=lr, l2=l2)
    probs = _sigmoid(x_std @ weights + bias)
    meta = {
        "feature_count": len(feature_names),
        "train_rows": int(train_mask.sum()),
        "train_positive": int(y[train_mask].sum()),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return probs.astype(np.float32), y, meta


def _evaluate_blocks(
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
                "precision": _fmt(float(metric["precision"])),
                "recall": _fmt(float(metric["recall"])),
                "f1": _fmt(float(metric["f1"])),
            }
        )
    return out


def _feature_auc_rows(
    *,
    rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
    target_name: str,
    blocks: Sequence[FrameRange],
    group_name: str,
) -> List[Dict[str, object]]:
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    labels = _labels(rows, target_name)
    out: List[Dict[str, object]] = []
    for feature in feature_names:
        values = _labels(rows, feature)
        for block in blocks:
            mask = _frame_mask(frame_ids, block)
            auc = _auc(values[mask], labels[mask]) if mask.any() else float("nan")
            out.append(
                {
                    "target": target_name,
                    "feature_group": group_name,
                    "feature": feature,
                    "split": block.name,
                    "n": int(mask.sum()),
                    "positive": int(labels[mask].sum()) if mask.any() else 0,
                    "auc": _fmt(auc),
                    "best_auc": _fmt(max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")),
                }
            )
    return out


def _oracle_feature_sets() -> Dict[str, tuple[str, ...]]:
    base_old16 = tuple(OLD16_FEATURES)
    base_temporal = (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES)
    return {
        "A_old16": base_old16,
        "B_old16_temporal_count": base_temporal,
        "C_plus_oracle_local_valid": (*base_temporal, "local_valid"),
        "D_plus_oracle_view_relevance": (*base_temporal, "target_visible_in_support"),
        "E_plus_oracle_same_track_support": (*base_temporal, "support_detected_same_track"),
        "F_plus_all_oracles": (*base_temporal, *ORACLE_FEATURES),
    }


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows = _read_csv(args.candidate_csv, frame_start=args.frame_start, frame_end=args.frame_end)
    audit_rows = _read_csv(args.audit_csv, frame_start=args.frame_start, frame_end=args.frame_end)
    rows = merge_candidate_and_audit_rows(candidate_rows, audit_rows)
    rows = add_non_gt_proxy_features(rows, support_high_conf=float(args.support_high_conf))
    if not rows:
        raise RuntimeError("No merged rows selected")

    train_range = FrameRange(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_guard = FrameRange(f"validation_guard_{args.validation_guard[0]}_{args.validation_guard[1]}", int(args.validation_guard[0]), int(args.validation_guard[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    all_blocks = [train_range, *threshold_blocks, validation_guard, *test_blocks]
    overall_block = FrameRange("overall", args.frame_start, args.frame_end)
    eval_blocks = [overall_block, *all_blocks]

    predictor_features = (
        *_available_features(rows, OLD16_FEATURES),
        *_available_features(rows, TEMPORAL_COUNT_FEATURES),
        *_available_features(rows, DERIVED_PROXY_FEATURES),
        *_available_features(rows, OPTIONAL_PROXY_FEATURES),
    )

    predictor_auc_rows: List[Dict[str, object]] = []
    predictor_metric_rows: List[Dict[str, object]] = []
    predictor_score_rows: List[Dict[str, object]] = []
    score_columns: List[str] = []

    for score_name, target_name in PREDICTOR_TARGETS:
        predictor_auc_rows.extend(
            _feature_auc_rows(
                rows=rows,
                feature_names=predictor_features,
                target_name=target_name,
                blocks=eval_blocks,
                group_name="non_gt_proxy",
            )
        )
        probs, labels, meta = _fit_probs(
            rows,
            predictor_features,
            target_name,
            train_range,
            epochs=int(args.epochs),
            lr=float(args.lr),
            l2=float(args.l2),
        )
        score_columns.append(score_name)
        for row, prob in zip(rows, probs):
            row[score_name] = float(prob)
        predictor_metric_rows.extend(
            _evaluate_blocks(
                rows=rows,
                probs=probs,
                labels=labels,
                blocks=eval_blocks,
                threshold=0.50,
                extra={
                    "target": target_name,
                    "score": score_name,
                    "feature_set": "non_gt_proxy",
                    "feature_count": int(meta["feature_count"]),
                    "selection_rule": "fixed_p0.50_probe",
                },
            )
        )

    for row in rows:
        predictor_score_rows.append(
            {
                "frame_id": _safe_int(row.get("frame_id")),
                "mode": row.get("mode", ""),
                "label": _safe_int(row.get("label")),
                "local_index": _safe_int(row.get("local_index")),
                "support_index": _safe_int(row.get("support_index")),
                "local_valid": _safe_int(row.get("local_valid")),
                "target_visible_in_support": _safe_int(row.get("target_visible_in_support")),
                "support_detected_same_track": _safe_int(row.get("support_detected_same_track")),
                "support_relevant": _safe_int(row.get("support_relevant")),
                **{name: _fmt(_safe_float(row.get(name))) for name in score_columns},
            }
        )

    oracle_feature_auc_rows = _feature_auc_rows(
        rows=rows,
        feature_names=ORACLE_FEATURES,
        target_name="label",
        blocks=eval_blocks,
        group_name="oracle_ablation",
    )

    oracle_metric_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    frame_ids = np.asarray([_safe_int(row.get("frame_id")) for row in rows], dtype=np.int32)
    promote_labels = _labels(rows, "label")
    for feature_set_name, feature_names in _oracle_feature_sets().items():
        probs, labels, meta = _fit_probs(
            rows,
            feature_names,
            "label",
            train_range,
            epochs=int(args.epochs),
            lr=float(args.lr),
            l2=float(args.l2),
        )
        selected_threshold, selection_rule = _selected_threshold(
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
                "selection_rule": selection_rule,
                "threshold_guard_pass": int(selection_rule != "fallback_p0.80"),
                "precision_guard": _fmt(float(args.precision_guard)),
                "feature_count": int(meta["feature_count"]),
            }
        )
        oracle_metric_rows.extend(
            _evaluate_blocks(
                rows=rows,
                probs=probs,
                labels=promote_labels,
                blocks=eval_blocks,
                threshold=selected_threshold,
                extra={
                    "target": "label",
                    "feature_set": feature_set_name,
                    "feature_count": int(meta["feature_count"]),
                    "selection_rule": selection_rule,
                    "threshold_guard_pass": int(selection_rule != "fallback_p0.80"),
                },
            )
        )
        block_lookup = {
            row["split"]: row
            for row in oracle_metric_rows
            if row["feature_set"] == feature_set_name and row["target"] == "label"
        }
        validation_f1 = _safe_float(block_lookup.get(validation_guard.name, {}).get("f1"))
        test_f1_values = [_safe_float(block_lookup.get(block.name, {}).get("f1")) for block in test_blocks]
        test_precision_values = [_safe_float(block_lookup.get(block.name, {}).get("precision")) for block in test_blocks]
        summary_rows.append(
            {
                "feature_set": feature_set_name,
                "selected_threshold": _fmt(selected_threshold),
                "selection_rule": selection_rule,
                "threshold_guard_pass": int(selection_rule != "fallback_p0.80"),
                "validation_f1": _fmt(validation_f1),
                "test_mean_f1": _fmt(float(np.mean(test_f1_values)) if test_f1_values else float("nan")),
                "test_mean_precision": _fmt(float(np.mean(test_precision_values)) if test_precision_values else float("nan")),
            }
        )

    sample_summary = []
    for block in eval_blocks:
        mask = _frame_mask(frame_ids, block)
        sample_summary.append(
            {
                "split": block.name,
                "frame_start": block.start,
                "frame_end": block.end,
                "rows": int(mask.sum()),
                "promote_positive": int(promote_labels[mask].sum()) if mask.any() else 0,
                "promote_positive_rate": _fmt(float(promote_labels[mask].mean()) if mask.any() else 0.0),
                "local_valid_rate": _fmt(float(_labels(rows, "local_valid")[mask].mean()) if mask.any() else 0.0),
                "target_visible_in_support_rate": _fmt(float(_labels(rows, "target_visible_in_support")[mask].mean()) if mask.any() else 0.0),
                "support_detected_same_track_rate": _fmt(float(_labels(rows, "support_detected_same_track")[mask].mean()) if mask.any() else 0.0),
                "support_relevant_rate": _fmt(float(_labels(rows, "support_relevant")[mask].mean()) if mask.any() else 0.0),
            }
        )

    _write_csv(
        output_dir / "predictor_target_auc.csv",
        predictor_auc_rows,
        ["target", "feature_group", "feature", "split", "n", "positive", "auc", "best_auc"],
    )
    _write_csv(
        output_dir / "predictor_logistic_metrics.csv",
        predictor_metric_rows,
        [
            "target",
            "score",
            "feature_set",
            "feature_count",
            "selection_rule",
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
            "precision",
            "recall",
            "f1",
        ],
    )
    _write_csv(
        output_dir / "predictor_scores.csv",
        predictor_score_rows,
        [
            "frame_id",
            "mode",
            "label",
            "local_index",
            "support_index",
            "local_valid",
            "target_visible_in_support",
            "support_detected_same_track",
            "support_relevant",
            *score_columns,
        ],
    )
    _write_csv(
        output_dir / "oracle_ablation_feature_auc.csv",
        oracle_feature_auc_rows,
        ["target", "feature_group", "feature", "split", "n", "positive", "auc", "best_auc"],
    )
    _write_csv(
        output_dir / "oracle_ablation_threshold_selection.csv",
        threshold_rows,
        ["feature_set", "selected_threshold", "selection_rule", "threshold_guard_pass", "precision_guard", "feature_count"],
    )
    _write_csv(
        output_dir / "oracle_ablation_logistic_metrics.csv",
        oracle_metric_rows,
        [
            "target",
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
            "precision",
            "recall",
            "f1",
        ],
    )
    _write_csv(
        output_dir / "oracle_ablation_summary.csv",
        summary_rows,
        [
            "feature_set",
            "selected_threshold",
            "selection_rule",
            "threshold_guard_pass",
            "validation_f1",
            "test_mean_f1",
            "test_mean_precision",
        ],
    )
    _write_csv(
        output_dir / "sample_split_summary.csv",
        sample_summary,
        [
            "split",
            "frame_start",
            "frame_end",
            "rows",
            "promote_positive",
            "promote_positive_rate",
            "local_valid_rate",
            "target_visible_in_support_rate",
            "support_detected_same_track_rate",
            "support_relevant_rate",
        ],
    )

    metadata = {
        "experiment_id": "exp_20260524_002_view_relevance_predictor_probe",
        "candidate_csv": str(args.candidate_csv),
        "audit_csv": str(args.audit_csv),
        "output_dir": str(output_dir),
        "rows": len(rows),
        "predictor_features": list(predictor_features),
        "oracle_features": list(ORACLE_FEATURES),
        "train_frames": args.train_frames,
        "threshold_blocks": args.threshold_blocks,
        "validation_guard": args.validation_guard,
        "test_blocks": args.test_blocks,
        "precision_guard": float(args.precision_guard),
        "support_high_conf": float(args.support_high_conf),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows), "predictor_feature_count": len(predictor_features)}, indent=2))


if __name__ == "__main__":
    main()
