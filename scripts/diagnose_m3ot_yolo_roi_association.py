#!/usr/bin/env python3
"""Diagnose M3OT cross-source association with YOLO ROI pooled embeddings."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from jetson_split_executor import YoloSplitExecutorJetson as YoloSplitExecutor
except ImportError:
    from jetson_split_executor import YoloSplitExecutor


BoxXYWH = Tuple[float, float, float, float]
FEATURE_NAMES = ("l15", "l18", "l21", "concat")


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xywh: BoxXYWH
    class_id: int
    visibility: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose M3OT cross-source YOLO ROI association.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 18, 21])
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--min-roi-size", type=int, default=1)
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


def _preprocess_image(image_path: Path, *, device: torch.device, img_w: int, img_h: int) -> tuple[torch.Tensor, int, int]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    orig_h, orig_w = bgr.shape[:2]
    resized = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
    return tensor.unsqueeze(0).to(device, non_blocking=True), orig_w, orig_h


def _l2_normalize_np(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm <= 0.0 or not math.isfinite(norm):
        return value.astype(np.float32)
    return (value / norm).astype(np.float32)


def _roi_pool_feature(
    fmap: torch.Tensor,
    box_xywh: BoxXYWH,
    *,
    orig_w: int,
    orig_h: int,
    img_w: int,
    img_h: int,
    min_roi_size: int,
) -> np.ndarray | None:
    if fmap.ndim == 4:
        fmap = fmap[0]
    if fmap.ndim != 3:
        return None
    _, feat_h, feat_w = fmap.shape
    x, y, w, h = box_xywh
    sx = float(img_w) / max(float(orig_w), 1.0)
    sy = float(img_h) / max(float(orig_h), 1.0)
    x1 = x * sx
    y1 = y * sy
    x2 = (x + w) * sx
    y2 = (y + h) * sy
    fx1 = max(0, min(feat_w - 1, int(math.floor(x1 / max(float(img_w), 1.0) * feat_w))))
    fy1 = max(0, min(feat_h - 1, int(math.floor(y1 / max(float(img_h), 1.0) * feat_h))))
    fx2 = max(0, min(feat_w, int(math.ceil(x2 / max(float(img_w), 1.0) * feat_w))))
    fy2 = max(0, min(feat_h, int(math.ceil(y2 / max(float(img_h), 1.0) * feat_h))))
    if fx2 - fx1 < min_roi_size or fy2 - fy1 < min_roi_size:
        return None
    roi = fmap[:, fy1:fy2, fx1:fx2]
    if roi.numel() == 0:
        return None
    pooled_mean = roi.mean(dim=(1, 2))
    pooled_max = roi.amax(dim=(1, 2))
    feature = torch.cat([pooled_mean, pooled_max], dim=0).detach().to(dtype=torch.float32).cpu().numpy()
    return _l2_normalize_np(feature)


class YoloRoiExtractor:
    def __init__(self, *, weights: Path, device: str, layers: Sequence[int]) -> None:
        self.layers = tuple(sorted({int(layer) for layer in layers}))
        if not self.layers:
            raise ValueError("At least one layer is required")
        self.executor = YoloSplitExecutor(model_path=weights.expanduser().resolve(), device=torch.device(device))
        self.device = self.executor.device
        n_layers = len(self.executor.net.model)
        for layer in self.layers:
            if layer < 0 or layer >= n_layers:
                raise ValueError(f"Invalid layer {layer}; model has {n_layers} layers")

    def frame_features(
        self,
        *,
        image_path: Path,
        boxes_by_track: Dict[int, MotBox],
        img_w: int,
        img_h: int,
        min_roi_size: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        tensor, orig_w, orig_h = _preprocess_image(image_path, device=self.device, img_w=img_w, img_h=img_h)
        outputs: Dict[int, Any] = {}
        max_layer = max(self.layers)
        with torch.no_grad():
            x = tensor
            for idx, module in enumerate(self.executor.net.model):
                x_in = x if idx == 0 else self.executor._build_module_input(idx, outputs)
                outputs[idx] = module(x_in)
                if idx >= max_layer:
                    break

        by_track: Dict[int, Dict[str, np.ndarray]] = {}
        for track_id, mot_box in boxes_by_track.items():
            per_layer: Dict[str, np.ndarray] = {}
            concat_parts: List[np.ndarray] = []
            for layer in self.layers:
                feature = _roi_pool_feature(
                    outputs[layer],
                    mot_box.box_xywh,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    img_w=img_w,
                    img_h=img_h,
                    min_roi_size=min_roi_size,
                )
                if feature is None:
                    continue
                name = f"l{layer}"
                per_layer[name] = feature
                concat_parts.append(feature)
            if concat_parts:
                per_layer["concat"] = _l2_normalize_np(np.concatenate(concat_parts))
                by_track[track_id] = per_layer
        return by_track


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return float("nan")
    labeled = [(float(score), 1) for score in pos_scores] + [(float(score), 0) for score in neg_scores]
    labeled.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    rank = 1
    idx = 0
    while idx < len(labeled):
        end = idx + 1
        while end < len(labeled) and labeled[end][0] == labeled[idx][0]:
            end += 1
        avg_rank = (rank + rank + (end - idx) - 1) / 2.0
        rank_sum_pos += avg_rank * sum(label for _, label in labeled[idx:end])
        rank += end - idx
        idx = end
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_pair_rows(args: argparse.Namespace) -> List[Dict[str, object]]:
    gt_a = _load_mot_gt(args.source_a_gt)
    gt_b = _load_mot_gt(args.source_b_gt)
    images_a = _list_images(args.source_a_image_dir)
    images_b = _list_images(args.source_b_image_dir)
    extractor = YoloRoiExtractor(weights=args.weights, device=args.device, layers=args.layers)
    layer_names = [f"l{int(layer)}" for layer in sorted({int(layer) for layer in args.layers})]
    feature_names = layer_names + ["concat"]
    rows: List[Dict[str, object]] = []

    for frame_id in range(args.frame_start, args.frame_end + 1):
        if frame_id not in images_a or frame_id not in images_b:
            continue
        ids_a = set(gt_a.get(frame_id, {}))
        ids_b = set(gt_b.get(frame_id, {}))
        shared_ids = sorted(ids_a & ids_b)
        if not shared_ids:
            continue
        features_a = extractor.frame_features(
            image_path=images_a[frame_id],
            boxes_by_track=gt_a.get(frame_id, {}),
            img_w=args.img_w,
            img_h=args.img_h,
            min_roi_size=args.min_roi_size,
        )
        features_b = extractor.frame_features(
            image_path=images_b[frame_id],
            boxes_by_track=gt_b.get(frame_id, {}),
            img_w=args.img_w,
            img_h=args.img_h,
            min_roi_size=args.min_roi_size,
        )
        for track_id in shared_ids:
            if track_id not in features_a or track_id not in features_b:
                continue
            candidate_ids = sorted(features_b)
            if len(candidate_ids) < 2:
                continue
            for candidate_track_id in candidate_ids:
                label = int(candidate_track_id == track_id)
                row: Dict[str, object] = {
                    "frame_id": frame_id,
                    "anchor_track_id": track_id,
                    "candidate_track_id": candidate_track_id,
                    "label": label,
                    "source_a_id": args.source_a_id,
                    "source_b_id": args.source_b_id,
                }
                for feature_name in feature_names:
                    if feature_name in features_a[track_id] and feature_name in features_b[candidate_track_id]:
                        row[f"{feature_name}_cosine"] = _cosine(
                            features_a[track_id][feature_name],
                            features_b[candidate_track_id][feature_name],
                        )
                    else:
                        row[f"{feature_name}_cosine"] = 0.0
                rows.append(row)
        if frame_id % 50 == 0:
            print(f"processed_frame={frame_id}")
    return rows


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
        for rank, row in enumerate(ordered, start=1):
            if int(row["label"]) == 1:
                out.append((frame_id, anchor_track_id, rank, len(ordered), float(row[score_key])))
                break
    return out


def _summary_rows(pair_rows: Sequence[Dict[str, object]], feature_names: Sequence[str]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for feature_name in feature_names:
        score_key = f"{feature_name}_cosine"
        pos_scores = [float(row[score_key]) for row in pair_rows if int(row["label"]) == 1]
        neg_scores = [float(row[score_key]) for row in pair_rows if int(row["label"]) == 0]
        ranks = _rank_groups(pair_rows, feature_name)
        top1 = sum(1 for _, _, rank, _, _ in ranks if rank <= 1)
        total = len(ranks)
        out.append(
            {
                "feature": feature_name,
                "n_positive": len(pos_scores),
                "n_negative": len(neg_scores),
                "positive_mean": _fmt(sum(pos_scores) / len(pos_scores) if pos_scores else float("nan")),
                "negative_mean": _fmt(sum(neg_scores) / len(neg_scores) if neg_scores else float("nan")),
                "auc": _fmt(_auc(pos_scores, neg_scores)),
                "top1_correct": top1,
                "top1_total": total,
                "top1_accuracy": _fmt(top1 / total if total else float("nan")),
            }
        )
    return out


def _topk_rows(pair_rows: Sequence[Dict[str, object]], feature_names: Sequence[str], top_k_values: Sequence[int]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    top_k = sorted({int(value) for value in top_k_values if int(value) > 0})
    for feature_name in feature_names:
        ranks = _rank_groups(pair_rows, feature_name)
        total = len(ranks)
        candidate_counts = [candidate_count for _, _, _, candidate_count, _ in ranks]
        reciprocal = [1.0 / rank for _, _, rank, _, _ in ranks]
        row: Dict[str, object] = {
            "feature": feature_name,
            "n_anchor": total,
            "mean_candidate_count": _fmt(sum(candidate_counts) / len(candidate_counts) if candidate_counts else float("nan")),
            "mrr": _fmt(sum(reciprocal) / len(reciprocal) if reciprocal else float("nan")),
        }
        for k in top_k:
            hits = sum(1 for _, _, rank, _, _ in ranks if rank <= k)
            random_expected = sum(min(k, count) / count for _, _, _, count, _ in ranks)
            random_topk = random_expected / total if total else float("nan")
            acc = hits / total if total else float("nan")
            row[f"top{k}_correct"] = hits
            row[f"top{k}_accuracy"] = _fmt(acc)
            row[f"random_top{k}_baseline"] = _fmt(random_topk)
            row[f"top{k}_lift_vs_random"] = _fmt(acc / random_topk if random_topk else float("nan"))
        out.append(row)
    return out


def _rank_detail_rows(pair_rows: Sequence[Dict[str, object]], feature_names: Sequence[str]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for feature_name in feature_names:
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


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    layer_names = [f"l{int(layer)}" for layer in sorted({int(layer) for layer in args.layers})]
    feature_names = layer_names + ["concat"]
    pair_rows = _build_pair_rows(args)
    if not pair_rows:
        raise RuntimeError("No ROI pair rows were generated")
    summary_rows = _summary_rows(pair_rows, feature_names)
    topk_rows = _topk_rows(pair_rows, feature_names, args.top_k)
    rank_rows = _rank_detail_rows(pair_rows, feature_names)

    pair_fields = [
        "frame_id",
        "anchor_track_id",
        "candidate_track_id",
        "label",
        "source_a_id",
        "source_b_id",
    ] + [f"{name}_cosine" for name in feature_names]
    summary_fields = [
        "feature",
        "n_positive",
        "n_negative",
        "positive_mean",
        "negative_mean",
        "auc",
        "top1_correct",
        "top1_total",
        "top1_accuracy",
    ]
    top_k = sorted({int(value) for value in args.top_k if int(value) > 0})
    topk_fields = ["feature", "n_anchor", "mean_candidate_count", "mrr"]
    for k in top_k:
        topk_fields.extend(
            [f"top{k}_correct", f"top{k}_accuracy", f"random_top{k}_baseline", f"top{k}_lift_vs_random"]
        )
    rank_fields = [
        "feature",
        "frame_id",
        "anchor_track_id",
        "positive_rank",
        "candidate_count",
        "positive_score",
        "reciprocal_rank",
    ]

    _write_csv(output_dir / "roi_pair_scores.csv", pair_rows, pair_fields)
    _write_csv(output_dir / "roi_pair_scores_sample.csv", pair_rows[: args.sample_limit], pair_fields)
    _write_csv(output_dir / "roi_summary.csv", summary_rows, summary_fields)
    _write_csv(output_dir / "roi_topk_summary.csv", topk_rows, topk_fields)
    _write_csv(output_dir / "roi_rank_detail.csv", rank_rows, rank_fields)

    print("=" * 96)
    print(f"pairs={len(pair_rows)}")
    print(f"saved: {output_dir / 'roi_summary.csv'}")
    for row in summary_rows:
        print(f"{row['feature']}: auc={row['auc']} top1={row['top1_accuracy']}")
    for row in topk_rows:
        topk_msg = " ".join(f"top{k}={row[f'top{k}_accuracy']}" for k in top_k)
        print(f"{row['feature']}: mrr={row['mrr']} {topk_msg}")
    print("=" * 96)


if __name__ == "__main__":
    main()
