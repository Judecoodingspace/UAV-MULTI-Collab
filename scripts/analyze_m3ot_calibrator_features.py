#!/usr/bin/env python3
"""Diagnose single-feature promotion signal in M3OT calibrator samples."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
class FrameBlock:
    name: str
    start: int
    end: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze M3OT calibrator feature AUC and collinearity.")
    parser.add_argument("--input-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        default=[1, 200, 201, 250, 251, 300, 301, 400, 401, 500, 501, 600],
        help="START END pairs for per-block diagnostics.",
    )
    parser.add_argument("--corr-threshold", type=float, default=0.85)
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


def _read_rows(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    required = {"frame_id", "label", *FEATURE_NAMES}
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


def _parse_blocks(values: Sequence[int]) -> List[FrameBlock]:
    if len(values) % 2 != 0:
        raise ValueError("--blocks must contain START END pairs")
    names = ["train", "calib", "val_old", "val_new", "test_401_500", "test_501_600"]
    blocks: List[FrameBlock] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        pair_idx = idx // 2
        name = names[pair_idx] if pair_idx < len(names) else f"block_{start}_{end}"
        blocks.append(FrameBlock(name=name, start=start, end=end))
    return blocks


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
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_ranks = ranks[labels > 0.5]
    return float((pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _feature_summary(feature: str, values: np.ndarray, labels: np.ndarray, *, split: str) -> Dict[str, object]:
    pos = values[labels > 0.5]
    neg = values[labels <= 0.5]
    auc = _auc(values, labels)
    best_auc = max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")
    direction = "higher_positive" if math.isfinite(auc) and auc >= 0.5 else "lower_positive"
    return {
        "split": split,
        "feature": feature,
        "n": int(len(labels)),
        "positive": int((labels > 0.5).sum()),
        "negative": int((labels <= 0.5).sum()),
        "auc": _fmt(auc),
        "best_auc": _fmt(best_auc),
        "direction": direction if math.isfinite(auc) else "",
        "pos_mean": _fmt(float(pos.mean()) if len(pos) else float("nan")),
        "neg_mean": _fmt(float(neg.mean()) if len(neg) else float("nan")),
        "mean_gap_pos_minus_neg": _fmt(float(pos.mean() - neg.mean()) if len(pos) and len(neg) else float("nan")),
        "std": _fmt(float(values.std()) if len(values) else float("nan")),
        "constant": int(float(values.std()) < 1e-12 if len(values) else 1),
    }


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(x.std()) < 1e-12 or float(y.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_rows(args.input_csv)
    if not rows:
        raise RuntimeError("No input rows found")
    frame_ids = np.asarray([int(float(row["frame_id"])) for row in rows], dtype=np.int32)
    labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)
    features = {
        name: np.asarray([float(row[name]) for row in rows], dtype=np.float32)
        for name in FEATURE_NAMES
    }
    blocks = _parse_blocks(args.blocks)

    overall_rows = [
        _feature_summary(name, values, labels, split="overall")
        for name, values in features.items()
    ]
    overall_rows.sort(key=lambda row: float(row["best_auc"] or 0.0), reverse=True)
    _write_csv(
        output_dir / "feature_auc_overall.csv",
        overall_rows,
        [
            "split",
            "feature",
            "n",
            "positive",
            "negative",
            "auc",
            "best_auc",
            "direction",
            "pos_mean",
            "neg_mean",
            "mean_gap_pos_minus_neg",
            "std",
            "constant",
        ],
    )

    by_block_rows: List[Dict[str, object]] = []
    for block in blocks:
        mask = (frame_ids >= block.start) & (frame_ids <= block.end)
        for name, values in features.items():
            by_block_rows.append(_feature_summary(name, values[mask], labels[mask], split=block.name))
    _write_csv(
        output_dir / "feature_auc_by_block.csv",
        by_block_rows,
        [
            "split",
            "feature",
            "n",
            "positive",
            "negative",
            "auc",
            "best_auc",
            "direction",
            "pos_mean",
            "neg_mean",
            "mean_gap_pos_minus_neg",
            "std",
            "constant",
        ],
    )

    block_auc_summary: List[Dict[str, object]] = []
    for name in FEATURE_NAMES:
        values = []
        for row in by_block_rows:
            if row["feature"] == name and row["best_auc"] != "":
                values.append(float(row["best_auc"]))
        block_auc_summary.append(
            {
                "feature": name,
                "mean_block_best_auc": _fmt(float(np.mean(values)) if values else float("nan")),
                "std_block_best_auc": _fmt(float(np.std(values)) if values else float("nan")),
                "min_block_best_auc": _fmt(float(np.min(values)) if values else float("nan")),
                "max_block_best_auc": _fmt(float(np.max(values)) if values else float("nan")),
                "valid_blocks": len(values),
            }
        )
    block_auc_summary.sort(key=lambda row: float(row["mean_block_best_auc"] or 0.0), reverse=True)
    _write_csv(
        output_dir / "feature_auc_block_stability.csv",
        block_auc_summary,
        ["feature", "mean_block_best_auc", "std_block_best_auc", "min_block_best_auc", "max_block_best_auc", "valid_blocks"],
    )

    matrix_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    for left in FEATURE_NAMES:
        row: Dict[str, object] = {"feature": left}
        for right in FEATURE_NAMES:
            corr = _pearson_corr(features[left], features[right])
            row[right] = _fmt(corr)
            if left < right and math.isfinite(corr) and abs(corr) >= float(args.corr_threshold):
                pair_rows.append({"feature_a": left, "feature_b": right, "pearson_corr": _fmt(corr), "abs_corr": _fmt(abs(corr))})
        matrix_rows.append(row)
    pair_rows.sort(key=lambda row: float(row["abs_corr"]), reverse=True)
    _write_csv(output_dir / "feature_correlation_matrix.csv", matrix_rows, ["feature", *FEATURE_NAMES])
    _write_csv(output_dir / "feature_collinearity_pairs.csv", pair_rows, ["feature_a", "feature_b", "pearson_corr", "abs_corr"])

    top3 = overall_rows[:3]
    bottom3 = list(reversed(overall_rows[-3:]))
    summary = {
        "input_csvs": [str(path) for path in args.input_csv],
        "samples": int(len(rows)),
        "positive": int((labels > 0.5).sum()),
        "negative": int((labels <= 0.5).sum()),
        "blocks": [{"name": item.name, "start": item.start, "end": item.end} for item in blocks],
        "top3_overall": top3,
        "bottom3_overall": bottom3,
        "collinearity_pair_count": len(pair_rows),
        "corr_threshold": float(args.corr_threshold),
    }
    (output_dir / "feature_diagnostics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"samples": summary["samples"], "positive": summary["positive"], "top3": top3, "collinear_pairs": len(pair_rows)}, indent=2))


if __name__ == "__main__":
    main()
