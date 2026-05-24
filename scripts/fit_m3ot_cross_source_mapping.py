#!/usr/bin/env python3
"""Fit diagnostic cross-source bbox mappings for M3OT MOT-format tracks."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.box_mapping import PointMapping, fit_point_mapping, write_mapping_bundle  # noqa: E402
from detection.backend_review import iou_xyxy  # noqa: E402


BoxXYWH = Tuple[float, float, float, float]
BoxXYXY = Tuple[float, float, float, float]


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xywh: BoxXYWH
    class_id: int
    visibility: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit M3OT cross-source box mapping from MOT track IDs.")
    parser.add_argument("--source-a-id", required=True, help="Target/base source id.")
    parser.add_argument("--source-a-gt", type=Path, required=True, help="Target/base MOT gt.txt.")
    parser.add_argument("--source-b-id", required=True, help="Source id to map into source A.")
    parser.add_argument("--source-b-gt", type=Path, required=True, help="Source-B MOT gt.txt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calib-start-frame", type=int, default=1)
    parser.add_argument("--calib-end-frame", type=int, default=300)
    parser.add_argument("--test-start-frame", type=int, default=301)
    parser.add_argument("--test-end-frame", type=int, default=600)
    parser.add_argument("--mapping-kind", nargs="+", default=["identity", "affine", "poly2"])
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=512)
    parser.add_argument("--iou-thres", type=float, default=0.30)
    parser.add_argument("--center-dist-diag-factor", type=float, default=0.30)
    return parser.parse_args()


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
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            by_frame[frame_id][track_id] = MotBox(
                frame_id=frame_id,
                track_id=track_id,
                box_xywh=(x, y, w, h),
                class_id=class_id,
                visibility=visibility,
            )
    return dict(by_frame)


def _xywh_to_xyxy(box: BoxXYWH) -> BoxXYXY:
    x, y, w, h = box
    return x, y, x + w, y + h


def _center(box: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0.0 else float("nan")


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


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


def _iter_pairs(
    target: Dict[int, Dict[int, MotBox]],
    source: Dict[int, Dict[int, MotBox]],
    *,
    start_frame: int,
    end_frame: int,
) -> Iterable[tuple[MotBox, MotBox]]:
    for frame_id in range(start_frame, end_frame + 1):
        target_frame = target.get(frame_id, {})
        source_frame = source.get(frame_id, {})
        for track_id in sorted(set(target_frame) & set(source_frame)):
            yield target_frame[track_id], source_frame[track_id]


def _box_points(box: Sequence[float]) -> List[tuple[float, float]]:
    x1, y1, x2, y2 = [float(value) for value in box]
    cx, cy = _center(box)
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (cx, cy)]


def _fit_points(pairs: Sequence[tuple[MotBox, MotBox]]) -> tuple[List[tuple[float, float]], List[tuple[float, float]]]:
    source_points: List[tuple[float, float]] = []
    target_points: List[tuple[float, float]] = []
    for target_box, source_box in pairs:
        target_xyxy = _xywh_to_xyxy(target_box.box_xywh)
        source_xyxy = _xywh_to_xyxy(source_box.box_xywh)
        target_points.extend(_box_points(target_xyxy))
        source_points.extend(_box_points(source_xyxy))
    return source_points, target_points


def _evaluate_mapping(
    mapping: PointMapping,
    pairs: Sequence[tuple[MotBox, MotBox]],
    *,
    split: str,
    iou_thres: float,
    center_dist_diag_factor: float,
) -> tuple[Dict[str, str], List[Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    ious: List[float] = []
    norm_dists: List[float] = []
    pass_count = 0
    for target_box, source_box in pairs:
        target_xyxy = _xywh_to_xyxy(target_box.box_xywh)
        source_xyxy = _xywh_to_xyxy(source_box.box_xywh)
        mapped = mapping.map_box(source_xyxy)
        if mapped is None:
            continue
        iou = iou_xyxy(mapped, target_xyxy)
        mx, my = _center(mapped)
        tx, ty = _center(target_xyxy)
        center_dist = math.hypot(mx - tx, my - ty)
        mean_diag = (_diag(mapped) + _diag(target_xyxy)) / 2.0
        norm_dist = _safe_ratio(center_dist, mean_diag)
        passes = iou >= iou_thres or (math.isfinite(norm_dist) and norm_dist <= center_dist_diag_factor)
        ious.append(iou)
        norm_dists.append(norm_dist)
        pass_count += int(passes)
        rows.append(
            {
                "split": split,
                "mapping_kind": mapping.kind,
                "frame_id": str(target_box.frame_id),
                "track_id": str(target_box.track_id),
                "target_box_xyxy": ",".join(_fmt(v) for v in target_xyxy),
                "source_box_xyxy": ",".join(_fmt(v) for v in source_xyxy),
                "mapped_box_xyxy": ",".join(_fmt(v) for v in mapped),
                "iou": _fmt(iou),
                "norm_center_dist": _fmt(norm_dist),
                "passes_rule": str(passes).lower(),
            }
        )
    n = len(rows)
    summary = {
        "split": split,
        "mapping_kind": mapping.kind,
        "n_pairs": str(n),
        "pass_count": str(pass_count),
        "pass_rate": _fmt(_safe_ratio(pass_count, n)),
        "iou_mean": _fmt(sum(ious) / len(ious) if ious else float("nan")),
        "iou_p50": _fmt(_percentile(ious, 0.50)),
        "iou_p90": _fmt(_percentile(ious, 0.90)),
        "norm_center_dist_p50": _fmt(_percentile(norm_dists, 0.50)),
        "norm_center_dist_p90": _fmt(_percentile(norm_dists, 0.90)),
    }
    return summary, rows


def _write_csv(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _select_mapping(summaries: Sequence[Dict[str, str]], mappings: Sequence[PointMapping]) -> PointMapping:
    calib_summaries = [row for row in summaries if row.get("split") == "calibration"]
    if not calib_summaries:
        raise ValueError("No calibration summaries available for mapping selection")
    best = max(
        calib_summaries,
        key=lambda row: (
            float(row.get("pass_rate") or 0.0),
            float(row.get("iou_p50") or 0.0),
            -float(row.get("norm_center_dist_p50") or 1e9),
        ),
    )
    kind = best["mapping_kind"]
    for mapping in mappings:
        if mapping.kind == kind:
            return mapping
    raise ValueError(f"Selected mapping kind not found: {kind}")


def main() -> None:
    args = _parse_args()
    target = _load_mot_gt(args.source_a_gt.expanduser())
    source = _load_mot_gt(args.source_b_gt.expanduser())
    calib_pairs = list(
        _iter_pairs(target, source, start_frame=args.calib_start_frame, end_frame=args.calib_end_frame)
    )
    test_pairs = list(_iter_pairs(target, source, start_frame=args.test_start_frame, end_frame=args.test_end_frame))
    source_points, target_points = _fit_points(calib_pairs)

    mappings: List[PointMapping] = []
    for kind in args.mapping_kind:
        mappings.append(
            fit_point_mapping(
                source_points,
                target_points,
                kind=kind,
                source_id=args.source_b_id,
                target_id=args.source_a_id,
                image_width=args.image_width,
                image_height=args.image_height,
            )
        )

    summaries: List[Dict[str, str]] = []
    detail_rows: List[Dict[str, str]] = []
    for mapping in mappings:
        for split, pairs in (("calibration", calib_pairs), ("test", test_pairs)):
            summary, rows = _evaluate_mapping(
                mapping,
                pairs,
                split=split,
                iou_thres=args.iou_thres,
                center_dist_diag_factor=args.center_dist_diag_factor,
            )
            summaries.append(summary)
            detail_rows.extend(rows)

    selected = _select_mapping(summaries, mappings)
    output_dir = args.output_dir.expanduser().resolve()
    summary_fields = [
        "split",
        "mapping_kind",
        "n_pairs",
        "pass_count",
        "pass_rate",
        "iou_mean",
        "iou_p50",
        "iou_p90",
        "norm_center_dist_p50",
        "norm_center_dist_p90",
    ]
    detail_fields = [
        "split",
        "mapping_kind",
        "frame_id",
        "track_id",
        "target_box_xyxy",
        "source_box_xyxy",
        "mapped_box_xyxy",
        "iou",
        "norm_center_dist",
        "passes_rule",
    ]
    _write_csv(output_dir / "mapping_summary.csv", summaries, summary_fields)
    _write_csv(output_dir / "mapping_pair_detail.csv", detail_rows, detail_fields)
    write_mapping_bundle(
        output_dir / "mapping.json",
        selected=selected,
        mappings=mappings,
        diagnostics=summaries,
        metadata={
            "source_a_id": args.source_a_id,
            "source_b_id": args.source_b_id,
            "source_a_gt": str(args.source_a_gt),
            "source_b_gt": str(args.source_b_gt),
            "calib_frame_range": [args.calib_start_frame, args.calib_end_frame],
            "test_frame_range": [args.test_start_frame, args.test_end_frame],
            "selected_by": "max calibration pass_rate, then iou_p50, then min norm_center_dist_p50",
        },
    )

    print("=" * 96)
    print(f"calibration_pairs={len(calib_pairs)} test_pairs={len(test_pairs)}")
    print(f"selected_mapping={selected.kind}")
    print(f"saved: {output_dir / 'mapping.json'}")
    print(f"saved: {output_dir / 'mapping_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
