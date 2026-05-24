#!/usr/bin/env python3
"""Probe pseudo-tracklet temporal features for M3OT promotion calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
PSEUDO_TEMPORAL_FEATURES = (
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
REFERENCE_FEATURES = ("temporal_count", "local_aspect", "reid_similarity")


@dataclass(frozen=True)
class FrameRange:
    name: str
    start: int
    end: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M3OT temporal feature probe on labeled calibrator samples.")
    parser.add_argument(
        "--input-set",
        nargs="+",
        action="append",
        required=True,
        metavar=("NAME", "CSV"),
        help="Named CSV set. Use: --input-set iou0.30 train.csv heldout.csv",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, nargs=2, default=[1, 200])
    parser.add_argument("--threshold-blocks", type=int, nargs="+", default=[201, 250, 251, 300])
    parser.add_argument("--validation-guard", type=int, nargs=2, default=[301, 400])
    parser.add_argument("--test-blocks", type=int, nargs="+", default=[401, 500, 501, 600])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.50, 0.60, 0.70, 0.80, 0.90])
    parser.add_argument("--precision-guard", type=float, default=0.86)
    parser.add_argument("--precision-drop-max", type=float, default=0.002)
    parser.add_argument("--success-f1-gain", type=float, default=0.03)
    parser.add_argument("--success-auc-gain", type=float, default=0.03)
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
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _parse_blocks(values: Sequence[int], *, prefix: str) -> List[FrameRange]:
    if len(values) % 2 != 0:
        raise ValueError(f"{prefix} must contain START END pairs")
    blocks: List[FrameRange] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid {prefix} block {start}-{end}")
        blocks.append(FrameRange(name=f"{prefix}_{start}_{end}", start=start, end=end))
    return blocks


def _read_rows(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    required = {"frame_id", "label", *OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *PSEUDO_TEMPORAL_FEATURES}
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as fh:
            current = list(csv.DictReader(fh))
        if not current:
            continue
        missing = sorted(required - set(current[0].keys()))
        if missing:
            raise RuntimeError(f"{path} is missing required columns: {missing}")
        rows.extend(current)
    rows.sort(key=lambda row: (int(float(row["frame_id"])), row.get("mode", ""), int(float(row.get("local_index", 0)))))
    return rows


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


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty((len(values),), dtype=np.float64)
    i = 0
    while i < len(sorted_values):
        j = i + 1
        while j < len(sorted_values) and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(x.std()) < 1e-12 or float(y.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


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


def _span_stats(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def _mean_or_nan(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def _feature_set(name: str) -> tuple[str, ...]:
    if name == "A_old16":
        return OLD16_FEATURES
    if name == "B_old16_temporal_count":
        return (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES)
    if name == "C_old16_temporal_count_pseudo":
        return (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *PSEUDO_TEMPORAL_FEATURES)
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
        block_metrics = []
        for block in threshold_blocks:
            mask = _frame_mask(frame_ids, block)
            block_metrics.append(_metrics(probs[mask], labels[mask], float(threshold)))
        if all(metric["precision"] >= float(precision_guard) for metric in block_metrics):
            guard_mask = _frame_mask(frame_ids, validation_guard)
            guard_metric = _metrics(probs[guard_mask], labels[guard_mask], float(threshold))
            if guard_metric["precision"] >= float(precision_guard):
                eligible.append((float(threshold), float(np.mean([metric["f1"] for metric in block_metrics]))))
    if eligible:
        selected, _score = max(eligible, key=lambda item: (item[1], -item[0]))
        return float(selected), "multi_block_precision_guard"
    return 0.80, "fallback_p0.80"


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_range = FrameRange(f"train_{int(args.train_frames[0])}_{int(args.train_frames[1])}", int(args.train_frames[0]), int(args.train_frames[1]))
    threshold_blocks = _parse_blocks(args.threshold_blocks, prefix="threshold")
    validation_guard = FrameRange(f"validation_guard_{int(args.validation_guard[0])}_{int(args.validation_guard[1])}", int(args.validation_guard[0]), int(args.validation_guard[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    all_blocks = [train_range, *threshold_blocks, validation_guard, *test_blocks]

    sample_rows: List[Dict[str, object]] = []
    auc_rows: List[Dict[str, object]] = []
    corr_rows: List[Dict[str, object]] = []
    span_rows: List[Dict[str, object]] = []
    model_rows: List[Dict[str, object]] = []
    success_rows: List[Dict[str, object]] = []

    input_manifest: Dict[str, List[str]] = {}
    for input_set in args.input_set:
        if len(input_set) < 2:
            raise ValueError("--input-set needs NAME and at least one CSV")
        set_name = str(input_set[0])
        paths = [Path(value) for value in input_set[1:]]
        input_manifest[set_name] = [str(path) for path in paths]
        rows = _read_rows(paths)
        frame_ids = np.asarray([int(float(row["frame_id"])) for row in rows], dtype=np.int32)
        labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)
        feature_values = {
            name: np.asarray([float(row[name]) for row in rows], dtype=np.float32)
            for name in (*OLD16_FEATURES, *TEMPORAL_COUNT_FEATURES, *PSEUDO_TEMPORAL_FEATURES)
        }

        for block in all_blocks:
            mask = _frame_mask(frame_ids, block)
            per_frame = [int(mask[frame_ids == frame_id].sum()) for frame_id in sorted(set(int(value) for value in frame_ids[mask].tolist()))]
            sample_rows.append(
                {
                    "input_set": set_name,
                    "split": block.name,
                    "frame_start": block.start,
                    "frame_end": block.end,
                    "samples": int(mask.sum()),
                    "positive": int(labels[mask].sum()),
                    "positive_rate": _fmt(float(labels[mask].mean()) if mask.any() else 0.0),
                    "mean_candidates_per_frame": _fmt(float(np.mean(per_frame)) if per_frame else 0.0),
                }
            )
            for feature in ("window_actual_span_frames", "local_window_actual_span_frames", "support_window_actual_span_frames"):
                stats = _span_stats(feature_values[feature][mask])
                span_rows.append(
                    {
                        "input_set": set_name,
                        "split": block.name,
                        "feature": feature,
                        "median": _fmt(stats["median"]),
                        "p90": _fmt(stats["p90"]),
                        "max": _fmt(stats["max"]),
                    }
                )
            cont = feature_values["local_tracklet_age"][mask] > 1.0
            span_rows.append(
                {
                    "input_set": set_name,
                    "split": block.name,
                    "feature": "pseudo_track_continuation_rate",
                    "median": "",
                    "p90": "",
                    "max": _fmt(float(cont.mean()) if len(cont) else 0.0),
                }
            )

        for feature in (*REFERENCE_FEATURES, *PSEUDO_TEMPORAL_FEATURES):
            auc = _auc(feature_values[feature], labels)
            auc_rows.append(
                {
                    "input_set": set_name,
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
                auc_rows.append(
                    {
                        "input_set": set_name,
                        "split": block.name,
                        "feature": feature,
                        "n": int(mask.sum()),
                        "positive": int(labels[mask].sum()),
                        "auc": _fmt(auc_b),
                        "best_auc": _fmt(max(auc_b, 1.0 - auc_b) if math.isfinite(auc_b) else float("nan")),
                    }
                )
            if feature != "temporal_count":
                pearson = _pearson(feature_values[feature], feature_values["temporal_count"])
                spearman = _pearson(_rankdata(feature_values[feature]), _rankdata(feature_values["temporal_count"]))
                corr_rows.append(
                    {
                        "input_set": set_name,
                        "feature": feature,
                        "pearson_with_temporal_count": _fmt(pearson),
                        "spearman_with_temporal_count": _fmt(spearman),
                    }
                )

        model_probs: Dict[str, np.ndarray] = {}
        for feature_set_name in ("A_old16", "B_old16_temporal_count", "C_old16_temporal_count_pseudo"):
            names = _feature_set(feature_set_name)
            x = np.asarray([[feature_values[name][idx] for name in names] for idx in range(len(rows))], dtype=np.float32)
            train_mask = _frame_mask(frame_ids, train_range)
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
            model_probs[feature_set_name] = probs
            selected_threshold, reason = _selected_threshold(
                probs=probs,
                labels=labels,
                frame_ids=frame_ids,
                threshold_blocks=threshold_blocks,
                validation_guard=validation_guard,
                thresholds=args.thresholds,
                precision_guard=float(args.precision_guard),
            )
            for block in [*threshold_blocks, validation_guard, *test_blocks]:
                mask = _frame_mask(frame_ids, block)
                threshold_roles = [(selected_threshold, "selected")]
                if abs(float(selected_threshold) - 0.80) > 1e-9:
                    threshold_roles.append((0.80, "fixed_p0.80"))
                for threshold, threshold_role in threshold_roles:
                    metric = _metrics(probs[mask], labels[mask], float(threshold))
                    model_rows.append(
                        {
                            "input_set": set_name,
                            "feature_set": feature_set_name,
                            "split": block.name,
                            "threshold": _fmt(float(threshold)),
                            "threshold_role": threshold_role,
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
        a_metrics = [
            _metrics(model_probs["A_old16"][_frame_mask(frame_ids, block)], labels[_frame_mask(frame_ids, block)], 0.80)
            for block in validation_blocks
        ]
        c_threshold, c_reason = _selected_threshold(
            probs=model_probs["C_old16_temporal_count_pseudo"],
            labels=labels,
            frame_ids=frame_ids,
            threshold_blocks=threshold_blocks,
            validation_guard=validation_guard,
            thresholds=args.thresholds,
            precision_guard=float(args.precision_guard),
        )
        c_metrics = [
            _metrics(
                model_probs["C_old16_temporal_count_pseudo"][_frame_mask(frame_ids, block)],
                labels[_frame_mask(frame_ids, block)],
                c_threshold,
            )
            for block in validation_blocks
        ]
        a_mean_f1 = float(np.mean([metric["f1"] for metric in a_metrics])) if a_metrics else 0.0
        c_mean_f1 = float(np.mean([metric["f1"] for metric in c_metrics])) if c_metrics else 0.0
        a_mean_precision = float(np.mean([metric["precision"] for metric in a_metrics])) if a_metrics else 0.0
        c_mean_precision = float(np.mean([metric["precision"] for metric in c_metrics])) if c_metrics else 0.0
        local_aspect_auc = next(
            float(row["best_auc"])
            for row in auc_rows
            if row["input_set"] == set_name and row["split"] == "overall" and row["feature"] == "local_aspect"
        )
        local_aspect_block_mean = _mean_or_nan(
            [
                    float(row["best_auc"])
                    for row in auc_rows
                    if row["input_set"] == set_name
                    and row["feature"] == "local_aspect"
                    and row["split"] in {block.name for block in validation_blocks}
                    and row["best_auc"] != ""
            ]
        )
        best_new_auc = max(
            float(row["best_auc"])
            for row in auc_rows
            if row["input_set"] == set_name and row["split"] == "overall" and row["feature"] in PSEUDO_TEMPORAL_FEATURES and row["best_auc"] != ""
        )
        best_new_block_mean = max(
            _mean_or_nan(
                [
                        float(row["best_auc"])
                        for row in auc_rows
                        if row["input_set"] == set_name
                        and row["feature"] == feature
                        and row["split"] in {block.name for block in validation_blocks}
                        and row["best_auc"] != ""
                ]
            )
            for feature in PSEUDO_TEMPORAL_FEATURES
        )
        success_rows.append(
            {
                "input_set": set_name,
                "local_aspect_auc": _fmt(local_aspect_auc),
                "best_pseudo_temporal_auc": _fmt(best_new_auc),
                "local_aspect_validation_block_mean_auc": _fmt(local_aspect_block_mean),
                "best_pseudo_temporal_validation_block_mean_auc": _fmt(best_new_block_mean),
                "temporal_selected_threshold": _fmt(c_threshold),
                "threshold_guard_pass": int(c_reason == "multi_block_precision_guard"),
                "feature_level_pass": int(
                    best_new_auc >= 0.65
                    and (
                        best_new_auc >= local_aspect_auc + float(args.success_auc_gain)
                        or best_new_block_mean >= local_aspect_block_mean + float(args.success_auc_gain)
                    )
                ),
                "validation_old16_p0.80_f1": _fmt(a_mean_f1),
                "validation_temporal_selected_f1": _fmt(c_mean_f1),
                "validation_f1_gain": _fmt(c_mean_f1 - a_mean_f1),
                "validation_old16_p0.80_precision": _fmt(a_mean_precision),
                "validation_temporal_selected_precision": _fmt(c_mean_precision),
                "precision_drop": _fmt(a_mean_precision - c_mean_precision),
                "logistic_level_pass": int(
                    c_mean_f1 >= a_mean_f1 + float(args.success_f1_gain)
                    and (a_mean_precision - c_mean_precision) <= float(args.precision_drop_max)
                ),
            }
        )

    _write_csv(output_dir / "sample_audit.csv", sample_rows, ["input_set", "split", "frame_start", "frame_end", "samples", "positive", "positive_rate", "mean_candidates_per_frame"])
    _write_csv(output_dir / "window_span_diagnostics.csv", span_rows, ["input_set", "split", "feature", "median", "p90", "max"])
    _write_csv(output_dir / "feature_auc.csv", auc_rows, ["input_set", "split", "feature", "n", "positive", "auc", "best_auc"])
    _write_csv(output_dir / "temporal_count_correlations.csv", corr_rows, ["input_set", "feature", "pearson_with_temporal_count", "spearman_with_temporal_count"])
    _write_csv(output_dir / "logistic_feature_set_metrics.csv", model_rows, ["input_set", "feature_set", "split", "threshold", "threshold_role", "selection_reason", "n", "positive", "tp", "fp", "fn", "precision", "recall", "f1"])
    _write_csv(output_dir / "success_criteria.csv", success_rows, ["input_set", "local_aspect_auc", "best_pseudo_temporal_auc", "local_aspect_validation_block_mean_auc", "best_pseudo_temporal_validation_block_mean_auc", "temporal_selected_threshold", "threshold_guard_pass", "feature_level_pass", "validation_old16_p0.80_f1", "validation_temporal_selected_f1", "validation_f1_gain", "validation_old16_p0.80_precision", "validation_temporal_selected_precision", "precision_drop", "logistic_level_pass"])

    summary = {
        "input_sets": input_manifest,
        "feature_sets": {
            "A_old16": list(_feature_set("A_old16")),
            "B_old16_temporal_count": list(_feature_set("B_old16_temporal_count")),
            "C_old16_temporal_count_pseudo": list(_feature_set("C_old16_temporal_count_pseudo")),
        },
        "threshold_blocks": [[item.start, item.end] for item in threshold_blocks],
        "validation_guard": [validation_guard.start, validation_guard.end],
        "test_blocks": [[item.start, item.end] for item in test_blocks],
        "precision_guard": float(args.precision_guard),
        "success": success_rows,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "input_sets": list(input_manifest), "success": success_rows}, indent=2))


if __name__ == "__main__":
    main()
