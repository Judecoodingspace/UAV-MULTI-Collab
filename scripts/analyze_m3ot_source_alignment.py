#!/usr/bin/env python3
"""Diagnose whether two M3OT MOT-format sources share aligned target IDs.

This script uses GT only for offline diagnosis. It does not feed GT into the
online B2/B3 fusion pipeline.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


BoxXYWH = Tuple[float, float, float, float]
BoxXYXY = Tuple[float, float, float, float]


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xywh: BoxXYWH
    conf: float
    class_id: int
    visibility: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze M3OT source GT alignment.")
    parser.add_argument("--source-a-id", type=str, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", type=str, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iou-thres", type=float, default=0.30)
    parser.add_argument("--center-dist-diag-factor", type=float, default=0.30)
    parser.add_argument("--sample-limit", type=int, default=200)
    return parser.parse_args()


def _xywh_to_xyxy(box: BoxXYWH) -> BoxXYXY:
    x, y, w, h = box
    return x, y, x + w, y + h


def _area_xyxy(box: BoxXYXY) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _iou(a: BoxXYXY, b: BoxXYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = _area_xyxy(a) + _area_xyxy(b) - inter
    return inter / union if union > 0.0 else 0.0


def _center(box: BoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _diag(box: BoxXYXY) -> float:
    x1, y1, x2, y2 = box
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0.0 else float("nan")


def _percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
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


def _mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _load_mot_gt(path: Path) -> Dict[int, Dict[int, MotBox]]:
    if not path.is_file():
        raise FileNotFoundError(f"GT file not found: {path}")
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
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            by_frame[frame_id][track_id] = MotBox(
                frame_id=frame_id,
                track_id=track_id,
                box_xywh=(x, y, w, h),
                conf=conf,
                class_id=class_id,
                visibility=visibility,
            )
    return dict(by_frame)


def _pair_metrics(
    a: MotBox,
    b: MotBox,
    *,
    source_a_id: str,
    source_b_id: str,
    iou_thres: float,
    center_dist_diag_factor: float,
) -> Dict[str, str]:
    a_xyxy = _xywh_to_xyxy(a.box_xywh)
    b_xyxy = _xywh_to_xyxy(b.box_xywh)
    iou = _iou(a_xyxy, b_xyxy)
    ax, ay = _center(a_xyxy)
    bx, by = _center(b_xyxy)
    center_dist = math.hypot(ax - bx, ay - by)
    a_diag = _diag(a_xyxy)
    b_diag = _diag(b_xyxy)
    mean_diag = (a_diag + b_diag) / 2.0
    norm_center_dist = _safe_ratio(center_dist, mean_diag)
    a_area = _area_xyxy(a_xyxy)
    b_area = _area_xyxy(b_xyxy)
    rule_iou = iou >= iou_thres
    rule_center = math.isfinite(norm_center_dist) and norm_center_dist <= center_dist_diag_factor
    return {
        "source_a_id": source_a_id,
        "source_b_id": source_b_id,
        "frame_id": str(a.frame_id),
        "track_id": str(a.track_id),
        "class_a": str(a.class_id),
        "class_b": str(b.class_id),
        "visibility_a": _fmt(a.visibility),
        "visibility_b": _fmt(b.visibility),
        "box_a_xywh": ",".join(_fmt(v) for v in a.box_xywh),
        "box_b_xywh": ",".join(_fmt(v) for v in b.box_xywh),
        "iou": _fmt(iou),
        "center_dist_px": _fmt(center_dist),
        "norm_center_dist": _fmt(norm_center_dist),
        "diag_a": _fmt(a_diag),
        "diag_b": _fmt(b_diag),
        "mean_diag": _fmt(mean_diag),
        "area_a": _fmt(a_area),
        "area_b": _fmt(b_area),
        "area_ratio_b_over_a": _fmt(_safe_ratio(b_area, a_area)),
        "width_ratio_b_over_a": _fmt(_safe_ratio(b.box_xywh[2], a.box_xywh[2])),
        "height_ratio_b_over_a": _fmt(_safe_ratio(b.box_xywh[3], a.box_xywh[3])),
        "passes_iou_rule": str(rule_iou).lower(),
        "passes_center_rule": str(rule_center).lower(),
        "passes_current_rule": str(rule_iou or rule_center).lower(),
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summarize_pairs(pair_rows: Sequence[Dict[str, str]]) -> Dict[str, str]:
    ious = [float(row["iou"]) for row in pair_rows if row["iou"]]
    norm_dists = [float(row["norm_center_dist"]) for row in pair_rows if row["norm_center_dist"]]
    center_dists = [float(row["center_dist_px"]) for row in pair_rows if row["center_dist_px"]]
    area_ratios = [float(row["area_ratio_b_over_a"]) for row in pair_rows if row["area_ratio_b_over_a"]]
    current_pass = [row["passes_current_rule"] == "true" for row in pair_rows]
    iou_pass = [row["passes_iou_rule"] == "true" for row in pair_rows]
    center_pass = [row["passes_center_rule"] == "true" for row in pair_rows]
    n = len(pair_rows)
    return {
        "n_shared_pairs": str(n),
        "iou_mean": _fmt(_mean(ious)),
        "iou_p10": _fmt(_percentile(ious, 0.10)),
        "iou_p50": _fmt(_percentile(ious, 0.50)),
        "iou_p90": _fmt(_percentile(ious, 0.90)),
        "center_dist_px_mean": _fmt(_mean(center_dists)),
        "center_dist_px_p50": _fmt(_percentile(center_dists, 0.50)),
        "center_dist_px_p90": _fmt(_percentile(center_dists, 0.90)),
        "norm_center_dist_mean": _fmt(_mean(norm_dists)),
        "norm_center_dist_p10": _fmt(_percentile(norm_dists, 0.10)),
        "norm_center_dist_p50": _fmt(_percentile(norm_dists, 0.50)),
        "norm_center_dist_p90": _fmt(_percentile(norm_dists, 0.90)),
        "area_ratio_b_over_a_mean": _fmt(_mean(area_ratios)),
        "area_ratio_b_over_a_p50": _fmt(_percentile(area_ratios, 0.50)),
        "passes_iou_rule_count": str(sum(iou_pass)),
        "passes_center_rule_count": str(sum(center_pass)),
        "passes_current_rule_count": str(sum(current_pass)),
        "passes_iou_rule_rate": _fmt(_safe_ratio(sum(iou_pass), n)),
        "passes_center_rule_rate": _fmt(_safe_ratio(sum(center_pass), n)),
        "passes_current_rule_rate": _fmt(_safe_ratio(sum(current_pass), n)),
    }


def _frame_rows(
    frames: Iterable[int],
    source_a: Dict[int, Dict[int, MotBox]],
    source_b: Dict[int, Dict[int, MotBox]],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for frame_id in sorted(frames):
        ids_a = set(source_a.get(frame_id, {}))
        ids_b = set(source_b.get(frame_id, {}))
        shared = ids_a & ids_b
        union = ids_a | ids_b
        rows.append(
            {
                "frame_id": str(frame_id),
                "n_ids_a": str(len(ids_a)),
                "n_ids_b": str(len(ids_b)),
                "n_shared_ids": str(len(shared)),
                "n_union_ids": str(len(union)),
                "shared_over_a": _fmt(_safe_ratio(len(shared), len(ids_a))),
                "shared_over_b": _fmt(_safe_ratio(len(shared), len(ids_b))),
                "shared_over_union": _fmt(_safe_ratio(len(shared), len(union))),
            }
        )
    return rows


def _overall_overlap_summary(frame_rows: Sequence[Dict[str, str]], pair_summary: Dict[str, str]) -> Dict[str, str]:
    n_frames = len(frame_rows)
    frames_with_shared = sum(int(row["n_shared_ids"]) > 0 for row in frame_rows)
    total_a = sum(int(row["n_ids_a"]) for row in frame_rows)
    total_b = sum(int(row["n_ids_b"]) for row in frame_rows)
    total_shared = sum(int(row["n_shared_ids"]) for row in frame_rows)
    total_union = sum(int(row["n_union_ids"]) for row in frame_rows)
    out = {
        "n_frames": str(n_frames),
        "frames_with_shared_ids": str(frames_with_shared),
        "frames_with_shared_ids_rate": _fmt(_safe_ratio(frames_with_shared, n_frames)),
        "total_ids_a_frame_counted": str(total_a),
        "total_ids_b_frame_counted": str(total_b),
        "total_shared_ids_frame_counted": str(total_shared),
        "total_union_ids_frame_counted": str(total_union),
        "shared_over_a": _fmt(_safe_ratio(total_shared, total_a)),
        "shared_over_b": _fmt(_safe_ratio(total_shared, total_b)),
        "shared_over_union": _fmt(_safe_ratio(total_shared, total_union)),
    }
    out.update(pair_summary)
    return out


def main() -> None:
    args = _parse_args()
    source_a = _load_mot_gt(args.source_a_gt.expanduser())
    source_b = _load_mot_gt(args.source_b_gt.expanduser())
    frames = sorted(set(source_a) | set(source_b))
    frame_rows = _frame_rows(frames, source_a, source_b)

    pair_rows: List[Dict[str, str]] = []
    for frame_id in frames:
        ids_a = set(source_a.get(frame_id, {}))
        ids_b = set(source_b.get(frame_id, {}))
        for track_id in sorted(ids_a & ids_b):
            pair_rows.append(
                _pair_metrics(
                    source_a[frame_id][track_id],
                    source_b[frame_id][track_id],
                    source_a_id=args.source_a_id,
                    source_b_id=args.source_b_id,
                    iou_thres=args.iou_thres,
                    center_dist_diag_factor=args.center_dist_diag_factor,
                )
            )

    pair_summary = _summarize_pairs(pair_rows)
    overlap_summary = _overall_overlap_summary(frame_rows, pair_summary)
    output_dir = args.output_dir.expanduser().resolve()

    frame_fields = [
        "frame_id",
        "n_ids_a",
        "n_ids_b",
        "n_shared_ids",
        "n_union_ids",
        "shared_over_a",
        "shared_over_b",
        "shared_over_union",
    ]
    pair_fields = [
        "source_a_id",
        "source_b_id",
        "frame_id",
        "track_id",
        "class_a",
        "class_b",
        "visibility_a",
        "visibility_b",
        "box_a_xywh",
        "box_b_xywh",
        "iou",
        "center_dist_px",
        "norm_center_dist",
        "diag_a",
        "diag_b",
        "mean_diag",
        "area_a",
        "area_b",
        "area_ratio_b_over_a",
        "width_ratio_b_over_a",
        "height_ratio_b_over_a",
        "passes_iou_rule",
        "passes_center_rule",
        "passes_current_rule",
    ]
    summary_fields = list(overlap_summary)
    _write_csv(output_dir / "gt_id_overlap_by_frame.csv", frame_rows, frame_fields)
    _write_csv(output_dir / "gt_pair_offset_detail.csv", pair_rows, pair_fields)
    _write_csv(output_dir / "sample_pair_matches.csv", pair_rows[: args.sample_limit], pair_fields)
    _write_csv(output_dir / "gt_id_overlap_summary.csv", [overlap_summary], summary_fields)

    print("=" * 96)
    print(f"source_a={args.source_a_id} rows={sum(len(v) for v in source_a.values())}")
    print(f"source_b={args.source_b_id} rows={sum(len(v) for v in source_b.values())}")
    print(f"frames={len(frames)} shared_pairs={len(pair_rows)}")
    print(f"passes_current_rule_rate={overlap_summary.get('passes_current_rule_rate', '')}")
    print(f"saved: {output_dir / 'gt_id_overlap_summary.csv'}")
    print(f"saved: {output_dir / 'gt_pair_offset_detail.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
