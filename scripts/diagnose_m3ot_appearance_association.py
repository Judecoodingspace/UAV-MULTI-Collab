#!/usr/bin/env python3
"""Diagnose single-frame appearance association for two M3OT sources.

This script uses GT track IDs only to construct positive/negative pairs for an
offline diagnostic. It does not use GT in an online fusion algorithm.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np


BoxXYWH = Tuple[float, float, float, float]


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xywh: BoxXYWH
    class_id: int
    visibility: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose M3OT cross-source appearance association.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--negative-mode", choices=("sampled", "all"), default="sampled")
    parser.add_argument("--max-negative-per-positive", type=int, default=5)
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--min-crop-size", type=int, default=4)
    parser.add_argument("--rgb-bins", type=int, default=8)
    parser.add_argument("--hsv-bins", type=int, default=8)
    parser.add_argument("--edge-bins", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--sample-limit", type=int, default=5000)
    return parser.parse_args()


def _load_mot_gt(path: Path) -> Dict[int, Dict[int, MotBox]]:
    if not path.is_file():
        raise FileNotFoundError(f"GT not found: {path}")
    by_frame: Dict[int, Dict[int, MotBox]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 comma-separated fields")
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            if w <= 0 or h <= 0:
                continue
            by_frame[frame_id][track_id] = MotBox(
                frame_id=frame_id,
                track_id=track_id,
                box_xywh=(x, y, w, h),
                class_id=class_id,
                visibility=visibility,
            )
    return dict(by_frame)


def _list_images(image_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for child in sorted(image_dir.expanduser().iterdir()):
        if child.is_file() and child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            try:
                out[int(child.stem)] = child
            except ValueError:
                continue
    return out


def _crop(image: np.ndarray, box: BoxXYWH, *, min_size: int) -> np.ndarray | None:
    height, width = image.shape[:2]
    x, y, w, h = box
    x1 = max(0, int(math.floor(x)))
    y1 = max(0, int(math.floor(y)))
    x2 = min(width, int(math.ceil(x + w)))
    y2 = min(height, int(math.ceil(y + h)))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return image[y1:y2, x1:x2]


def _norm_hist(hist: np.ndarray) -> np.ndarray:
    hist = hist.astype(np.float32).reshape(-1)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def _rgb_hist(crop: np.ndarray, bins: int) -> np.ndarray:
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    parts = []
    for channel in range(3):
        hist = cv2.calcHist([rgb], [channel], None, [bins], [0, 256])
        parts.append(_norm_hist(hist))
    return np.concatenate(parts)


def _hsv_hist(crop: np.ndarray, bins: int) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_bins = max(1, bins)
    sv_bins = max(1, bins)
    h_hist = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [sv_bins], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], None, [sv_bins], [0, 256])
    return np.concatenate([_norm_hist(h_hist), _norm_hist(s_hist), _norm_hist(v_hist)])


def _edge_hist(crop: np.ndarray, bins: int) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.asarray([float(np.count_nonzero(edges)) / max(1.0, float(edges.size))], dtype=np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    mask = mag > 1e-3
    if np.any(mask):
        hist, _ = np.histogram(angle[mask] % 180.0, bins=bins, range=(0.0, 180.0), weights=mag[mask])
        orient = _norm_hist(hist.astype(np.float32))
    else:
        orient = np.zeros((bins,), dtype=np.float32)
    return np.concatenate([edge_density, orient])


def _feature(crop: np.ndarray, args: argparse.Namespace) -> Dict[str, np.ndarray]:
    rgb = _rgb_hist(crop, args.rgb_bins)
    hsv = _hsv_hist(crop, args.hsv_bins)
    edge = _edge_hist(crop, args.edge_bins)
    combined = np.concatenate([rgb, hsv, edge]).astype(np.float32)
    return {
        "rgb": rgb.astype(np.float32),
        "hsv": hsv.astype(np.float32),
        "edge": edge.astype(np.float32),
        "combined": combined,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = 0.0
    total = 0
    for pos in pos_scores:
        for neg in neg_scores:
            total += 1
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total if total else float("nan")


def _top1_accuracy(rows: Sequence[Dict[str, object]], feature_name: str) -> tuple[int, int, float]:
    grouped: Dict[tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["frame_id"]), int(row["anchor_track_id"]))].append(row)
    correct = 0
    total = 0
    score_key = f"{feature_name}_cosine"
    for pair_rows in grouped.values():
        if not any(int(row["label"]) == 1 for row in pair_rows):
            continue
        best = max(pair_rows, key=lambda row: float(row[score_key]))
        correct += int(int(best["label"]) == 1)
        total += 1
    return correct, total, correct / total if total else float("nan")


def _rank_groups(rows: Sequence[Dict[str, object]], feature_name: str) -> List[tuple[int, int, int, int, float]]:
    grouped: Dict[tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["frame_id"]), int(row["anchor_track_id"]))].append(row)

    score_key = f"{feature_name}_cosine"
    out: List[tuple[int, int, int, int, float]] = []
    for (frame_id, anchor_track_id), pair_rows in grouped.items():
        if not any(int(row["label"]) == 1 for row in pair_rows):
            continue
        ordered = sorted(pair_rows, key=lambda row: float(row[score_key]), reverse=True)
        rank = -1
        positive_score = 0.0
        for idx, row in enumerate(ordered, start=1):
            if int(row["label"]) == 1:
                rank = idx
                positive_score = float(row[score_key])
                break
        if rank > 0:
            out.append((frame_id, anchor_track_id, rank, len(ordered), positive_score))
    return out


def _topk_rows(pair_rows: Sequence[Dict[str, object]], top_k_values: Sequence[int]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    top_k = sorted({int(value) for value in top_k_values if int(value) > 0})
    for feature_name in ("rgb", "hsv", "edge", "combined"):
        rank_groups = _rank_groups(pair_rows, feature_name)
        total = len(rank_groups)
        candidate_counts = [candidate_count for _, _, _, candidate_count, _ in rank_groups]
        reciprocal_ranks = [1.0 / rank for _, _, rank, _, _ in rank_groups]
        base: Dict[str, object] = {
            "feature": feature_name,
            "n_anchor": total,
            "mean_candidate_count": _fmt(sum(candidate_counts) / len(candidate_counts) if candidate_counts else float("nan")),
            "mrr": _fmt(sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else float("nan")),
        }
        for k in top_k:
            hits = sum(1 for _, _, rank, _, _ in rank_groups if rank <= k)
            random_expected = sum(min(k, candidate_count) / candidate_count for _, _, _, candidate_count, _ in rank_groups)
            random_topk = random_expected / total if total else float("nan")
            acc = hits / total if total else float("nan")
            base[f"top{k}_correct"] = hits
            base[f"top{k}_accuracy"] = _fmt(acc)
            base[f"random_top{k}_baseline"] = _fmt(random_topk)
            base[f"top{k}_lift_vs_random"] = _fmt(acc / random_topk if random_topk and math.isfinite(random_topk) else float("nan"))
        out.append(base)
    return out


def _rank_detail_rows(pair_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for feature_name in ("rgb", "hsv", "edge", "combined"):
        for frame_id, anchor_track_id, rank, candidate_count, positive_score in _rank_groups(pair_rows, feature_name):
            rows.append(
                {
                    "feature": feature_name,
                    "frame_id": frame_id,
                    "anchor_track_id": anchor_track_id,
                    "positive_rank": rank,
                    "candidate_count": candidate_count,
                    "positive_score": _fmt(positive_score),
                    "reciprocal_rank": _fmt(1.0 / rank),
                }
            )
    return rows


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_pair_rows(args: argparse.Namespace) -> List[Dict[str, object]]:
    rng = random.Random(args.seed)
    gt_a = _load_mot_gt(args.source_a_gt)
    gt_b = _load_mot_gt(args.source_b_gt)
    images_a = _list_images(args.source_a_image_dir)
    images_b = _list_images(args.source_b_image_dir)
    rows: List[Dict[str, object]] = []

    for frame_id in range(args.frame_start, args.frame_end + 1):
        if frame_id not in images_a or frame_id not in images_b:
            continue
        ids_a = set(gt_a.get(frame_id, {}))
        ids_b = set(gt_b.get(frame_id, {}))
        shared_ids = sorted(ids_a & ids_b)
        if not shared_ids:
            continue
        image_a = cv2.imread(str(images_a[frame_id]), cv2.IMREAD_COLOR)
        image_b = cv2.imread(str(images_b[frame_id]), cv2.IMREAD_COLOR)
        if image_a is None or image_b is None:
            continue

        features_a: Dict[int, Dict[str, np.ndarray]] = {}
        features_b: Dict[int, Dict[str, np.ndarray]] = {}
        for track_id in sorted(ids_a):
            crop = _crop(image_a, gt_a[frame_id][track_id].box_xywh, min_size=args.min_crop_size)
            if crop is not None:
                features_a[track_id] = _feature(crop, args)
        for track_id in sorted(ids_b):
            crop = _crop(image_b, gt_b[frame_id][track_id].box_xywh, min_size=args.min_crop_size)
            if crop is not None:
                features_b[track_id] = _feature(crop, args)

        for track_id in shared_ids:
            if track_id not in features_a or track_id not in features_b:
                continue
            candidate_neg_ids = [other for other in sorted(features_b) if other != track_id]
            if not candidate_neg_ids:
                continue
            if args.negative_mode == "all":
                selected_neg_ids = candidate_neg_ids
            else:
                selected_neg_ids = rng.sample(
                    candidate_neg_ids,
                    k=min(args.max_negative_per_positive, len(candidate_neg_ids)),
                )
            pair_ids = [(track_id, 1)] + [(neg_id, 0) for neg_id in selected_neg_ids]
            for candidate_track_id, label in pair_ids:
                fa = features_a[track_id]
                fb = features_b[candidate_track_id]
                row = {
                    "frame_id": frame_id,
                    "anchor_track_id": track_id,
                    "candidate_track_id": candidate_track_id,
                    "label": label,
                    "source_a_id": args.source_a_id,
                    "source_b_id": args.source_b_id,
                }
                for feature_name in ("rgb", "hsv", "edge", "combined"):
                    row[f"{feature_name}_cosine"] = _cosine(fa[feature_name], fb[feature_name])
                rows.append(row)
    return rows


def _summary_rows(pair_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    labels = [int(row["label"]) for row in pair_rows]
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = sum(1 for label in labels if label == 0)
    for feature_name in ("rgb", "hsv", "edge", "combined"):
        score_key = f"{feature_name}_cosine"
        pos_scores = [float(row[score_key]) for row in pair_rows if int(row["label"]) == 1]
        neg_scores = [float(row[score_key]) for row in pair_rows if int(row["label"]) == 0]
        top_correct, top_total, top_acc = _top1_accuracy(pair_rows, feature_name)
        out.append(
            {
                "feature": feature_name,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "positive_mean": _fmt(sum(pos_scores) / len(pos_scores) if pos_scores else float("nan")),
                "negative_mean": _fmt(sum(neg_scores) / len(neg_scores) if neg_scores else float("nan")),
                "positive_p50": _fmt(_percentile(pos_scores, 0.50)),
                "negative_p50": _fmt(_percentile(neg_scores, 0.50)),
                "auc": _fmt(_auc(pos_scores, neg_scores)),
                "top1_correct": top_correct,
                "top1_total": top_total,
                "top1_accuracy": _fmt(top_acc),
            }
        )
    return out


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    pair_rows = _build_pair_rows(args)
    if not pair_rows:
        raise RuntimeError("No appearance pairs were generated")
    summary_rows = _summary_rows(pair_rows)
    topk_rows = _topk_rows(pair_rows, args.top_k)
    rank_detail_rows = _rank_detail_rows(pair_rows)
    pair_fields = [
        "frame_id",
        "anchor_track_id",
        "candidate_track_id",
        "label",
        "source_a_id",
        "source_b_id",
        "rgb_cosine",
        "hsv_cosine",
        "edge_cosine",
        "combined_cosine",
    ]
    summary_fields = [
        "feature",
        "n_positive",
        "n_negative",
        "positive_mean",
        "negative_mean",
        "positive_p50",
        "negative_p50",
        "auc",
        "top1_correct",
        "top1_total",
        "top1_accuracy",
    ]
    top_k = sorted({int(value) for value in args.top_k if int(value) > 0})
    topk_fields = ["feature", "n_anchor", "mean_candidate_count", "mrr"]
    for k in top_k:
        topk_fields.extend(
            [
                f"top{k}_correct",
                f"top{k}_accuracy",
                f"random_top{k}_baseline",
                f"top{k}_lift_vs_random",
            ]
        )
    rank_detail_fields = [
        "feature",
        "frame_id",
        "anchor_track_id",
        "positive_rank",
        "candidate_count",
        "positive_score",
        "reciprocal_rank",
    ]
    _write_csv(output_dir / "appearance_pair_scores.csv", pair_rows, pair_fields)
    _write_csv(output_dir / "appearance_summary.csv", summary_rows, summary_fields)
    _write_csv(output_dir / "appearance_topk_summary.csv", topk_rows, topk_fields)
    _write_csv(output_dir / "appearance_rank_detail.csv", rank_detail_rows, rank_detail_fields)
    _write_csv(output_dir / "appearance_pair_scores_sample.csv", pair_rows[: args.sample_limit], pair_fields)

    print("=" * 96)
    print(f"pairs={len(pair_rows)}")
    print(f"saved: {output_dir / 'appearance_summary.csv'}")
    for row in summary_rows:
        print(
            f"{row['feature']}: auc={row['auc']} top1={row['top1_accuracy']} "
            f"pos_mean={row['positive_mean']} neg_mean={row['negative_mean']}"
        )
    for row in topk_rows:
        topk_msg = " ".join(f"top{k}={row[f'top{k}_accuracy']}" for k in top_k)
        print(f"{row['feature']}: mrr={row['mrr']} {topk_msg}")
    print("=" * 96)


if __name__ == "__main__":
    main()
