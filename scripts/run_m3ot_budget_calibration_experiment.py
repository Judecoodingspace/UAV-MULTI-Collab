#!/usr/bin/env python3
"""Offline calibration and budgeted promotion sweep for M3OT candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np


FEATURE_NAMES = (
    "local_score",
    "support_score",
    "reid_similarity",
    "reid_margin",
    "local_quality",
    "support_quality",
    "mutual",
    "temporal_count",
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


@dataclass(frozen=True)
class FrameRange:
    name: str
    start: int
    end: int

    def contains(self, frame_id: int) -> bool:
        return self.start <= int(frame_id) <= self.end


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline calibration and budgeted top-k candidate promotion sweep.")
    parser.add_argument("--input-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--calib-frames", type=int, nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--selection-blocks", type=int, nargs="+")
    parser.add_argument("--test-blocks", type=int, nargs="+", required=True)
    parser.add_argument("--selection-rule", choices=["single_block", "conservative_multiblock"], default="single_block")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--lambda-values", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument(
        "--risk-proxies",
        nargs="+",
        default=["local_score", "support_score", "reid_margin"],
        choices=["local_score", "support_score", "reid_margin"],
    )
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--random-seeds", type=int, default=20)
    return parser.parse_args()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _fmt(value: float) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if not math.isfinite(float(value)):
        return ""
    return f"{float(value):.6f}"


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    required = {"frame_id", "label", *FEATURE_NAMES}
    missing = sorted(required - set(rows[0].keys())) if rows else sorted(required)
    if missing:
        raise RuntimeError(f"Input CSV is missing required columns: {missing}")
    return rows


def _read_many(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in paths:
        rows.extend(_read_rows(path))
    rows.sort(key=lambda row: (int(float(row["frame_id"])), row.get("mode", ""), int(float(row.get("local_index", 0))), int(float(row.get("support_index", 0)))))
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _frame_mask(frame_ids: np.ndarray, frame_range: FrameRange) -> np.ndarray:
    return (frame_ids >= frame_range.start) & (frame_ids <= frame_range.end)


def _parse_test_blocks(values: Sequence[int]) -> List[FrameRange]:
    if len(values) % 2 != 0:
        raise ValueError("--test-blocks must contain START END pairs")
    blocks: List[FrameRange] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid test block {start}-{end}")
        blocks.append(FrameRange(name=f"test_{start}_{end}", start=start, end=end))
    return blocks


def _parse_blocks(values: Sequence[int] | None, *, prefix: str) -> List[FrameRange]:
    if not values:
        return []
    if len(values) % 2 != 0:
        raise ValueError(f"--{prefix}-blocks must contain START END pairs")
    blocks: List[FrameRange] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid {prefix} block {start}-{end}")
        blocks.append(FrameRange(name=f"{prefix}_{start}_{end}", start=start, end=end))
    return blocks


def _unique_ranges(ranges: Sequence[FrameRange]) -> List[FrameRange]:
    seen: set[tuple[str, int, int]] = set()
    unique: List[FrameRange] = []
    for frame_range in ranges:
        key = (frame_range.name, frame_range.start, frame_range.end)
        if key in seen:
            continue
        seen.add(key)
        unique.append(frame_range)
    return unique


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


def _fit_platt(p_raw_calib: np.ndarray, y_calib: np.ndarray, *, epochs: int = 2000, lr: float = 0.02, l2: float = 1e-3) -> tuple[float, float]:
    x = _logit(p_raw_calib).astype(np.float32)
    a = 1.0
    b = 0.0
    for _ in range(int(epochs)):
        probs = _sigmoid(a * x + b)
        error = probs - y_calib
        grad_a = float(np.mean(error * x) + l2 * (a - 1.0))
        grad_b = float(np.mean(error))
        a -= lr * grad_a
        b -= lr * grad_b
    return float(a), float(b)


@dataclass
class IsotonicModel:
    thresholds: np.ndarray
    values: np.ndarray

    def predict(self, scores: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.thresholds, scores, side="right") - 1
        idx = np.clip(idx, 0, len(self.values) - 1)
        return self.values[idx]


def _fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> IsotonicModel:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(float)
    blocks: List[Dict[str, float]] = []
    for score, label in zip(sorted_scores, sorted_labels):
        blocks.append({"start": float(score), "end": float(score), "sum": float(label), "weight": 1.0})
        while len(blocks) >= 2:
            left = blocks[-2]
            right = blocks[-1]
            if left["sum"] / left["weight"] <= right["sum"] / right["weight"]:
                break
            merged = {
                "start": left["start"],
                "end": right["end"],
                "sum": left["sum"] + right["sum"],
                "weight": left["weight"] + right["weight"],
            }
            blocks[-2:] = [merged]
    thresholds = np.asarray([block["start"] for block in blocks], dtype=np.float32)
    values = np.asarray([block["sum"] / block["weight"] for block in blocks], dtype=np.float32)
    return IsotonicModel(thresholds=thresholds, values=values)


def _classification_counts(pred: np.ndarray, labels: np.ndarray) -> Dict[str, int]:
    truth = labels > 0.5
    selected = pred.astype(bool)
    tp = int(np.logical_and(selected, truth).sum())
    fp = int(np.logical_and(selected, ~truth).sum())
    fn = int(np.logical_and(~selected, truth).sum())
    tn = int(np.logical_and(~selected, ~truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _metrics_from_counts(counts: Mapping[str, int]) -> Dict[str, float]:
    tp = int(counts["tp"])
    fp = int(counts["fp"])
    fn = int(counts["fn"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (tp + fp) if (tp + fp) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "false_promotion_rate": fpr}


def _ece(probs: np.ndarray, labels: np.ndarray, bins: int) -> tuple[float, List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    total = max(len(probs), 1)
    ece = 0.0
    for bin_idx in range(int(bins)):
        lo = bin_idx / float(bins)
        hi = (bin_idx + 1) / float(bins)
        if bin_idx == bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        n = int(mask.sum())
        if n:
            conf = float(probs[mask].mean())
            acc = float(labels[mask].mean())
            gap = abs(acc - conf)
            ece += (n / total) * gap
        else:
            conf = 0.0
            acc = 0.0
            gap = 0.0
        rows.append(
            {
                "bin": bin_idx,
                "lo": _fmt(lo),
                "hi": _fmt(hi),
                "n": n,
                "mean_confidence": _fmt(conf),
                "empirical_positive_rate": _fmt(acc),
                "abs_gap": _fmt(gap),
            }
        )
    return float(ece), rows


def _calibration_metrics(probs: np.ndarray, labels: np.ndarray, bins: int) -> tuple[Dict[str, float], List[Dict[str, object]]]:
    ece, rows = _ece(probs, labels, bins)
    brier = float(np.mean((probs - labels) ** 2)) if len(labels) else 0.0
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    nll = float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))) if len(labels) else 0.0
    return {"ece": ece, "brier": brier, "nll": nll}, rows


def _risk_values(rows: Sequence[Mapping[str, str]], proxy: str) -> np.ndarray:
    if proxy == "local_score":
        return 1.0 - np.asarray([float(row["local_score"]) for row in rows], dtype=np.float32)
    if proxy == "support_score":
        return 1.0 - np.asarray([float(row["support_score"]) for row in rows], dtype=np.float32)
    if proxy == "reid_margin":
        margins = np.asarray([float(row["reid_margin"]) for row in rows], dtype=np.float32)
        lo = float(np.min(margins)) if len(margins) else 0.0
        hi = float(np.max(margins)) if len(margins) else 1.0
        norm = (margins - lo) / max(hi - lo, 1e-6)
        return 1.0 - norm
    raise ValueError(f"Unsupported risk proxy: {proxy}")


def _topk_predictions(frame_ids: np.ndarray, probs: np.ndarray, risk: np.ndarray, *, k: int, lam: float) -> np.ndarray:
    utility = probs - float(lam) * risk
    pred = np.zeros((len(probs),), dtype=bool)
    for frame_id in sorted(set(int(value) for value in frame_ids.tolist())):
        idx = np.where(frame_ids == frame_id)[0]
        if not len(idx):
            continue
        ranked = idx[np.argsort(-utility[idx], kind="mergesort")]
        for item_idx in ranked[: int(k)]:
            if utility[item_idx] > 0.0:
                pred[item_idx] = True
    return pred


def _promotion_stats(pred: np.ndarray, frame_ids: np.ndarray) -> Dict[str, float]:
    counts = []
    for frame_id in sorted(set(int(value) for value in frame_ids.tolist())):
        counts.append(int(pred[frame_ids == frame_id].sum()))
    values = np.asarray(counts, dtype=np.float32) if counts else np.zeros((0,), dtype=np.float32)
    return {
        "mean_promoted_per_frame": float(values.mean()) if len(values) else 0.0,
        "var_promoted_per_frame": float(values.var()) if len(values) else 0.0,
    }


def _policy_row(
    *,
    split: str,
    policy_id: str,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    pred: np.ndarray,
    calibrator: str = "",
    k: int | str = "",
    lam: float | str = "",
    risk_proxy: str = "",
) -> Dict[str, object]:
    counts = _classification_counts(pred, labels)
    metrics = _metrics_from_counts(counts)
    promo = _promotion_stats(pred, frame_ids)
    row: Dict[str, object] = {
        "split": split,
        "policy_id": policy_id,
        "calibrator": calibrator,
        "k": k,
        "lambda": "" if lam == "" else _fmt(float(lam)),
        "risk_proxy": risk_proxy,
        "n": int(len(labels)),
        "positive": int(labels.sum()),
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        "tn": counts["tn"],
        "precision": _fmt(metrics["precision"]),
        "recall": _fmt(metrics["recall"]),
        "f1": _fmt(metrics["f1"]),
        "false_promotion_rate": _fmt(metrics["false_promotion_rate"]),
        "mean_promoted_per_frame": _fmt(promo["mean_promoted_per_frame"]),
        "var_promoted_per_frame": _fmt(promo["var_promoted_per_frame"]),
    }
    return row


def _apply_mask(values: Mapping[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {key: value[mask] for key, value in values.items()}


def _random_same_count_rows(
    *,
    split: str,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    reference_pred: np.ndarray,
    seeds: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    unique_frames = sorted(set(int(value) for value in frame_ids.tolist()))
    for seed in range(int(seeds)):
        rng = random.Random(seed)
        pred = np.zeros((len(labels),), dtype=bool)
        for frame_id in unique_frames:
            idx = np.where(frame_ids == frame_id)[0].tolist()
            count = int(reference_pred[np.asarray(idx, dtype=np.int64)].sum())
            if count <= 0:
                continue
            chosen = rng.sample(idx, min(count, len(idx)))
            pred[np.asarray(chosen, dtype=np.int64)] = True
        rows.append(_policy_row(split=split, policy_id=f"random_same_count_seed{seed}", labels=labels, frame_ids=frame_ids, pred=pred))
    return rows


def _row_float(row: Mapping[str, object], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value != "" else 0.0


def _allowed_calibrators(
    *,
    calibration_rows: Sequence[Mapping[str, object]],
    selection_ranges: Sequence[FrameRange],
    min_ece_improvement: float = 0.30,
    max_brier_worse: float = 0.005,
) -> Dict[str, Dict[str, object]]:
    allowed: Dict[str, Dict[str, object]] = {
        "raw": {
            "allowed": True,
            "mean_ece_improvement": 0.0,
            "mean_brier_delta": 0.0,
            "reason": "raw_baseline",
        }
    }
    rows_by_key = {(str(row["split"]), str(row["calibrator"])): row for row in calibration_rows}
    for calibrator in ("platt", "isotonic"):
        improvements: List[float] = []
        brier_deltas: List[float] = []
        for frame_range in selection_ranges:
            raw = rows_by_key.get((frame_range.name, "raw"))
            cal = rows_by_key.get((frame_range.name, calibrator))
            if raw is None or cal is None:
                continue
            raw_ece = _row_float(raw, "ece")
            cal_ece = _row_float(cal, "ece")
            improvement = (raw_ece - cal_ece) / max(raw_ece, 1e-9)
            improvements.append(float(improvement))
            brier_deltas.append(_row_float(cal, "brier") - _row_float(raw, "brier"))
        mean_improvement = float(np.mean(improvements)) if improvements else 0.0
        mean_brier_delta = float(np.mean(brier_deltas)) if brier_deltas else 0.0
        ok = mean_improvement >= float(min_ece_improvement) and mean_brier_delta <= float(max_brier_worse)
        allowed[calibrator] = {
            "allowed": bool(ok),
            "mean_ece_improvement": mean_improvement,
            "mean_brier_delta": mean_brier_delta,
            "reason": "passed_selection_calibration_rule" if ok else "failed_selection_calibration_rule",
        }
    return allowed


def _select_policy(
    *,
    sweep_rows: Sequence[Mapping[str, object]],
    selection_ranges: Sequence[FrameRange],
    rule: str,
    allowed_calibrators: Mapping[str, Mapping[str, object]],
) -> Dict[str, object]:
    selection_names = [item.name for item in selection_ranges]
    selection_rows = [row for row in sweep_rows if row.get("split") in selection_names]
    if not selection_rows:
        raise RuntimeError("No selection rows found")

    if rule == "single_block":
        first = selection_ranges[0].name
        fixed = [row for row in selection_rows if row["split"] == first and row["policy_id"] == "raw_fixed_p0.80"]
        precision_floor = _row_float(fixed[0], "precision") - 0.002 if fixed else 0.0
        candidates = [
            row
            for row in selection_rows
            if row["split"] == first and row.get("k", "") != "" and allowed_calibrators.get(str(row.get("calibrator", "")), {}).get("allowed", False)
        ]
        eligible = [row for row in candidates if _row_float(row, "precision") >= precision_floor]
        selected = max(
            eligible or candidates,
            key=lambda row: (
                _row_float(row, "f1"),
                _row_float(row, "precision"),
                -_row_float(row, "var_promoted_per_frame"),
                -_row_float(row, "mean_promoted_per_frame"),
            ),
        )
        return {
            "selected": dict(selected),
            "constraint_satisfied": bool(eligible),
            "selection_rule": rule,
            "precision_floor": precision_floor,
            "fpr_margin": "",
            "eligible_count": len(eligible),
            "candidate_count": len(candidates),
            "fallback_reason": "" if eligible else "no_candidate_met_single_block_precision_floor",
        }

    rows_by_policy: Dict[str, List[Mapping[str, object]]] = {}
    for row in selection_rows:
        if row.get("k", "") == "":
            continue
        calibrator = str(row.get("calibrator", ""))
        if not allowed_calibrators.get(calibrator, {}).get("allowed", False):
            continue
        rows_by_policy.setdefault(str(row["policy_id"]), []).append(row)

    eligible: List[tuple[str, List[Mapping[str, object]]]] = []
    precision_floors: Dict[str, float] = {}
    fpr_floors: Dict[str, float] = {}
    for name in selection_names:
        baseline_rows = [row for row in selection_rows if row["split"] == name and row["policy_id"] == "raw_fixed_p0.80"]
        if not baseline_rows:
            raise RuntimeError(f"raw_fixed_p0.80 baseline missing for selection block {name}")
        baseline = baseline_rows[0]
        precision_floors[name] = _row_float(baseline, "precision") - 0.002
        fpr_floors[name] = _row_float(baseline, "false_promotion_rate") + 0.02

    for policy_id, rows in rows_by_policy.items():
        by_split = {str(row["split"]): row for row in rows}
        if not all(name in by_split for name in selection_names):
            continue
        ok = True
        for name in selection_names:
            row = by_split[name]
            if _row_float(row, "precision") < precision_floors[name]:
                ok = False
            if _row_float(row, "false_promotion_rate") > fpr_floors[name]:
                ok = False
        if ok:
            eligible.append((policy_id, [by_split[name] for name in selection_names]))

    def aggregate_key(item: tuple[str, List[Mapping[str, object]]]) -> tuple[float, float, float, float]:
        _policy_id, rows = item
        return (
            float(np.mean([_row_float(row, "f1") for row in rows])),
            float(np.mean([_row_float(row, "recall") for row in rows])),
            float(np.mean([_row_float(row, "precision") for row in rows])),
            -float(np.mean([_row_float(row, "var_promoted_per_frame") for row in rows])),
        )

    if eligible:
        selected_policy_id, selected_rows = max(eligible, key=aggregate_key)
        selected = dict(selected_rows[0])
        selected["policy_id"] = selected_policy_id
        return {
            "selected": selected,
            "constraint_satisfied": True,
            "selection_rule": rule,
            "precision_floor": precision_floors,
            "fpr_margin": fpr_floors,
            "eligible_count": len(eligible),
            "candidate_count": len(rows_by_policy),
            "fallback_reason": "",
        }

    fallback_rows = [row for row in selection_rows if row["policy_id"] == "raw_fixed_p0.80"]
    selected = dict(fallback_rows[0])
    return {
        "selected": selected,
        "constraint_satisfied": False,
        "selection_rule": rule,
        "precision_floor": precision_floors,
        "fpr_margin": fpr_floors,
        "eligible_count": 0,
        "candidate_count": len(rows_by_policy),
        "fallback_reason": "no_budget_candidate_met_multiblock_precision_and_fpr_guards",
    }


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_many(args.input_csv)
    frame_ids = np.asarray([int(float(row["frame_id"])) for row in rows], dtype=np.int32)
    labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)
    x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=np.float32)

    train_range = FrameRange("train", int(args.train_frames[0]), int(args.train_frames[1]))
    calib_range = FrameRange("calib", int(args.calib_frames[0]), int(args.calib_frames[1]))
    selection_ranges = _parse_blocks(args.selection_blocks, prefix="selection")
    if not selection_ranges:
        selection_ranges = [calib_range]
    test_ranges = _parse_test_blocks(args.test_blocks)
    all_ranges = _unique_ranges([train_range, calib_range, *selection_ranges, *test_ranges])

    train_mask = _frame_mask(frame_ids, train_range)
    calib_mask = _frame_mask(frame_ids, calib_range)
    if not train_mask.any() or not calib_mask.any():
        raise RuntimeError("Train and calibration ranges must both contain at least one sample")

    mean = x[train_mask].mean(axis=0)
    scale = x[train_mask].std(axis=0)
    scale = np.maximum(scale, 1e-6)
    x_scaled = (x - mean) / scale
    weights, bias = _train_logistic(
        x_scaled[train_mask],
        labels[train_mask],
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
    )
    p_raw = _sigmoid(x_scaled @ weights + bias)

    platt_a, platt_b = _fit_platt(p_raw[calib_mask], labels[calib_mask])
    p_platt = _sigmoid(platt_a * _logit(p_raw) + platt_b)
    iso_model = _fit_isotonic(p_raw[calib_mask], labels[calib_mask])
    p_iso = iso_model.predict(p_raw)
    prob_by_name = {"raw": p_raw, "platt": p_platt, "isotonic": p_iso}

    audit_rows: List[Dict[str, object]] = []
    for frame_range in all_ranges:
        mask = _frame_mask(frame_ids, frame_range)
        frame_count = len(set(int(value) for value in frame_ids[mask].tolist()))
        per_frame = [int(mask[frame_ids == frame_id].sum()) for frame_id in sorted(set(int(value) for value in frame_ids[mask].tolist()))]
        audit_rows.append(
            {
                "split": frame_range.name,
                "frame_start": frame_range.start,
                "frame_end": frame_range.end,
                "frames_with_candidates": frame_count,
                "samples": int(mask.sum()),
                "positive": int(labels[mask].sum()),
                "positive_rate": _fmt(float(labels[mask].mean()) if mask.any() else 0.0),
                "mean_candidates_per_frame": _fmt(float(np.mean(per_frame)) if per_frame else 0.0),
                "var_candidates_per_frame": _fmt(float(np.var(per_frame)) if per_frame else 0.0),
            }
        )
    _write_csv(
        output_dir / "sample_audit.csv",
        audit_rows,
        [
            "split",
            "frame_start",
            "frame_end",
            "frames_with_candidates",
            "samples",
            "positive",
            "positive_rate",
            "mean_candidates_per_frame",
            "var_candidates_per_frame",
        ],
    )

    calibration_rows: List[Dict[str, object]] = []
    reliability_rows: List[Dict[str, object]] = []
    for split_range in all_ranges:
        mask = _frame_mask(frame_ids, split_range)
        for name, probs in prob_by_name.items():
            metrics, bins = _calibration_metrics(probs[mask], labels[mask], int(args.ece_bins))
            calibration_rows.append(
                {
                    "split": split_range.name,
                    "calibrator": name,
                    "n": int(mask.sum()),
                    "positive": int(labels[mask].sum()),
                    "ece": _fmt(metrics["ece"]),
                    "brier": _fmt(metrics["brier"]),
                    "nll": _fmt(metrics["nll"]),
                }
            )
            for item in bins:
                item = dict(item)
                item["split"] = split_range.name
                item["calibrator"] = name
                reliability_rows.append(item)
    _write_csv(output_dir / "calibration_metrics.csv", calibration_rows, ["split", "calibrator", "n", "positive", "ece", "brier", "nll"])
    _write_csv(
        output_dir / "reliability_bins.csv",
        reliability_rows,
        ["split", "calibrator", "bin", "lo", "hi", "n", "mean_confidence", "empirical_positive_rate", "abs_gap"],
    )

    sweep_rows: List[Dict[str, object]] = []
    risk_by_proxy = {str(risk_proxy): _risk_values(rows, str(risk_proxy)) for risk_proxy in args.risk_proxies}

    for split_range in [*selection_ranges, *test_ranges]:
        mask = _frame_mask(frame_ids, split_range)
        split_labels = labels[mask]
        split_frames = frame_ids[mask]
        for cal_name, probs_all in prob_by_name.items():
            split_probs = probs_all[mask]
            sweep_rows.append(
                _policy_row(
                    split=split_range.name,
                    policy_id=f"{cal_name}_fixed_p0.80",
                    calibrator=cal_name,
                    labels=split_labels,
                    frame_ids=split_frames,
                    pred=split_probs >= 0.80,
                )
            )
            sweep_rows.append(
                _policy_row(
                    split=split_range.name,
                    policy_id=f"{cal_name}_fixed_p0.60",
                    calibrator=cal_name,
                    labels=split_labels,
                    frame_ids=split_frames,
                    pred=split_probs >= 0.60,
                )
            )
            for risk_proxy in args.risk_proxies:
                risk = risk_by_proxy[str(risk_proxy)][mask]
                for k in args.k_values:
                    for lam in args.lambda_values:
                        pred = _topk_predictions(split_frames, split_probs, risk, k=int(k), lam=float(lam))
                        row = _policy_row(
                            split=split_range.name,
                            policy_id=f"{cal_name}_topk{k}_lambda{float(lam):.2f}_{risk_proxy}",
                            calibrator=cal_name,
                            k=int(k),
                            lam=float(lam),
                            risk_proxy=str(risk_proxy),
                            labels=split_labels,
                            frame_ids=split_frames,
                            pred=pred,
                        )
                        sweep_rows.append(row)
        sweep_rows.append(
            _policy_row(
                split=split_range.name,
                policy_id="always_promote_lowconf",
                labels=split_labels,
                frame_ids=split_frames,
                pred=np.ones((len(split_labels),), dtype=bool),
            )
        )
        sweep_rows.append(
            _policy_row(
                split=split_range.name,
                policy_id="candidate_oracle",
                labels=split_labels,
                frame_ids=split_frames,
                pred=split_labels > 0.5,
            )
        )

    _write_csv(
        output_dir / "budget_policy_sweep.csv",
        sweep_rows,
        [
            "split",
            "policy_id",
            "calibrator",
            "k",
            "lambda",
            "risk_proxy",
            "n",
            "positive",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "false_promotion_rate",
            "mean_promoted_per_frame",
            "var_promoted_per_frame",
        ],
    )

    allowed_calibrators = _allowed_calibrators(
        calibration_rows=calibration_rows,
        selection_ranges=selection_ranges,
    )
    selection = _select_policy(
        sweep_rows=sweep_rows,
        selection_ranges=selection_ranges,
        rule=str(args.selection_rule),
        allowed_calibrators=allowed_calibrators,
    )
    selected = selection["selected"]
    selected_k = "" if selected.get("k", "") == "" else int(selected["k"])
    selected_lambda = "" if selected.get("lambda", "") == "" else float(selected["lambda"])
    selected_payload = {
        "selected_policy_id": selected["policy_id"],
        "selected_calibrator": selected["calibrator"],
        "selected_k": selected_k,
        "selected_lambda": selected_lambda,
        "selected_risk_proxy": selected["risk_proxy"],
        "precision_floor": selection["precision_floor"],
        "fpr_guard": selection["fpr_margin"],
        "constraint_satisfied": bool(selection["constraint_satisfied"]),
        "selection_rule": selection["selection_rule"],
        "eligible_count": int(selection["eligible_count"]),
        "candidate_count": int(selection["candidate_count"]),
        "fallback_reason": selection["fallback_reason"],
        "allowed_calibrators": allowed_calibrators,
        "selected_calib_metrics": {
            "precision": float(selected["precision"]),
            "recall": float(selected["recall"]),
            "f1": float(selected["f1"]),
            "false_promotion_rate": float(selected["false_promotion_rate"]),
            "mean_promoted_per_frame": float(selected["mean_promoted_per_frame"]),
            "var_promoted_per_frame": float(selected["var_promoted_per_frame"]),
        },
        "platt": {"a": platt_a, "b": platt_b},
        "isotonic_blocks": int(len(iso_model.values)),
        "train_range": [train_range.start, train_range.end],
        "calib_range": [calib_range.start, calib_range.end],
        "selection_blocks": [[item.start, item.end] for item in selection_ranges],
        "test_blocks": [[item.start, item.end] for item in test_ranges],
    }
    (output_dir / "selected_budget_policy.json").write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    selected_rows = [row for row in sweep_rows if row["policy_id"] == selected["policy_id"] or row["policy_id"] in {"raw_fixed_p0.80", "raw_fixed_p0.60", "always_promote_lowconf", "candidate_oracle"}]
    selection_block_rows = [row for row in selected_rows if row["split"] in {item.name for item in selection_ranges}]
    _write_csv(
        output_dir / "selection_block_metrics.csv",
        selection_block_rows,
        [
            "split",
            "policy_id",
            "calibrator",
            "k",
            "lambda",
            "risk_proxy",
            "n",
            "positive",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "false_promotion_rate",
            "mean_promoted_per_frame",
            "var_promoted_per_frame",
        ],
    )
    test_block_rows = [row for row in selected_rows if row["split"] in {item.name for item in test_ranges}]
    _write_csv(
        output_dir / "test_block_metrics.csv",
        test_block_rows,
        [
            "split",
            "policy_id",
            "calibrator",
            "k",
            "lambda",
            "risk_proxy",
            "n",
            "positive",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "false_promotion_rate",
            "mean_promoted_per_frame",
            "var_promoted_per_frame",
        ],
    )

    random_rows: List[Dict[str, object]] = []
    for split_range in [*selection_ranges, *test_ranges]:
        mask = _frame_mask(frame_ids, split_range)
        split_labels = labels[mask]
        split_frames = frame_ids[mask]
        split_probs = p_raw[mask]
        random_rows.extend(
            _random_same_count_rows(
                split=split_range.name,
                labels=split_labels,
                frame_ids=split_frames,
                reference_pred=split_probs >= 0.80,
                seeds=int(args.random_seeds),
            )
        )
    _write_csv(
        output_dir / "random_promote_summary.csv",
        random_rows,
        [
            "split",
            "policy_id",
            "calibrator",
            "k",
            "lambda",
            "risk_proxy",
            "n",
            "positive",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "false_promotion_rate",
            "mean_promoted_per_frame",
            "var_promoted_per_frame",
        ],
    )

    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "input_csv": str(args.input_csv),
                "input_csvs": [str(path) for path in args.input_csv],
                "feature_names": FEATURE_NAMES,
                "k_values": [int(value) for value in args.k_values],
                "lambda_values": [float(value) for value in args.lambda_values],
                "risk_proxies": list(args.risk_proxies),
                "selection_rule": str(args.selection_rule),
                "selection_blocks": [[item.start, item.end] for item in selection_ranges],
                "test_blocks": [[item.start, item.end] for item in test_ranges],
                "ece_bins": int(args.ece_bins),
                "note": "Candidate-level offline experiment; detection-level F1 requires a later fusion-script run.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(selected_payload, indent=2))


if __name__ == "__main__":
    main()
