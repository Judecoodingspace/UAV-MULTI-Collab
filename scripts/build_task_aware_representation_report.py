#!/usr/bin/env python3
"""
Merge representation quality/cost tables and build task-aware winner maps.

Inputs are intentionally optional so the report can be built incrementally:
  - scale-aware GT CSV for action/representation quality.
  - split scale-consistency CSV for p3/p4/p5 preservation quality.
  - phase-1 candidates CSV and/or detail CSVs for latency/payload costs.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


REPRESENTATION_FIELDS = [
    "candidate_scope",
    "candidate_id",
    "candidate_name",
    "device_id",
    "network_profile",
    "resolution",
    "img_h",
    "img_w",
    "action_id",
    "split",
    "codec",
    "quality_overall",
    "quality_small",
    "quality_medium",
    "quality_large",
    "latency_ms",
    "payload_bytes",
    "source_quality",
    "source_cost",
]

WINNER_FIELDS = [
    "preference",
    "device_id",
    "network_profile",
    "resolution",
    "candidate_id",
    "candidate_name",
    "candidate_scope",
    "quality_overall",
    "quality_small",
    "quality_medium",
    "quality_large",
    "latency_ms",
    "payload_bytes",
    "score",
]


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build task-aware representation comparison tables.")
    parser.add_argument("--scale-gt-csv", type=Path, nargs="*", default=[], help="Scale-aware GT CSVs.")
    parser.add_argument("--split-scale-csv", type=Path, nargs="*", default=[], help="Split scale consistency CSVs.")
    parser.add_argument(
        "--phase1-candidates-csv",
        type=Path,
        default=repo_root / "outputs" / "device_profiles" / "_analysis" / "device_candidates_merged.csv",
        help="Phase-1 candidate CSV used for split latency/payload costs.",
    )
    parser.add_argument(
        "--phase2-summary-csv",
        type=Path,
        nargs="*",
        default=[],
        help="Phase-2 summary CSVs used for action latency/payload costs.",
    )
    parser.add_argument(
        "--representation-detail-csv",
        type=Path,
        nargs="*",
        default=[],
        help="bbox/proposal detail CSVs from benchmark_bbox_representations_jetson.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "outputs" / "task_aware_split",
        help="Output directory.",
    )
    return parser.parse_args()


def _read_csvs(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"CSV not found: {resolved}")
        with resolved.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                row["_source_csv"] = str(resolved)
                rows.append(row)
    return rows


def _to_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def _resolution_from_row(row: Mapping[str, str]) -> str:
    if row.get("resolution"):
        return str(row["resolution"])
    img_h = str(row.get("img_h", "")).strip()
    img_w = str(row.get("img_w", "")).strip()
    if img_h and img_w:
        return f"{img_h}x{img_w}"
    return ""


def _mean(values: Iterable[float]) -> float:
    vals = [value for value in values if math.isfinite(value)]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def _build_phase1_cost_index(path: Path | None) -> Dict[Tuple[str, str, str, str], Dict[str, float]]:
    if path is None:
        return {}
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        return {}
    out: Dict[Tuple[str, str, str, str], Dict[str, float]] = {}
    with resolved.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (
                str(row.get("device_id", "")),
                _resolution_from_row(row),
                str(row.get("split", "")),
                str(row.get("codec", "")),
            )
            out[key] = {
                "latency_ms": _to_float(row.get("local_roundtrip_total_mean_ms")),
                "payload_bytes": _to_float(row.get("payload_compressed_bytes_mean")),
            }
    return out


def _build_phase2_cost_index(paths: Sequence[Path]) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    rows = _read_csvs(paths)
    out: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for row in rows:
        key = (
            str(row.get("sender_device_id", "")),
            str(row.get("network_profile", "")),
            str(row.get("action_id", "")),
        )
        payload = _to_float(row.get("uplink_bytes_mean"), 0.0)
        out[key] = {
            "latency_ms": _to_float(row.get("e2e_mean_ms")),
            "payload_bytes": payload,
        }
    return out


def _build_detail_cost_index(paths: Sequence[Path]) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    rows = _read_csvs(paths)
    grouped: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (
            str(row.get("sender_device_id", "")),
            str(row.get("network_profile", "")),
            str(row.get("action_id", "")),
        )
        grouped[key]["latency_ms"].append(_to_float(row.get("e2e_total_ms")))
        grouped[key]["payload_bytes"].append(_to_float(row.get("payload_json_bytes"), 0.0))
    return {
        key: {
            "latency_ms": _mean(values["latency_ms"]),
            "payload_bytes": _mean(values["payload_bytes"]),
        }
        for key, values in grouped.items()
    }


def _rows_from_scale_gt(
    paths: Sequence[Path],
    *,
    phase2_cost: Mapping[Tuple[str, str, str], Dict[str, float]],
    detail_cost: Mapping[Tuple[str, str, str], Dict[str, float]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in _read_csvs(paths):
        device_id = str(row.get("sender_device_id", ""))
        network_profile = str(row.get("network_profile", ""))
        action_id = str(row.get("action_id", ""))
        cost_key = (device_id, network_profile, action_id)
        cost = detail_cost.get(cost_key) or phase2_cost.get(cost_key) or {}
        name = str(row.get("action_name", action_id))
        out.append(
            {
                "candidate_scope": "gt_action",
                "candidate_id": action_id,
                "candidate_name": name,
                "device_id": device_id,
                "network_profile": network_profile,
                "resolution": _resolution_from_row(row),
                "img_h": str(row.get("img_h", "")),
                "img_w": str(row.get("img_w", "")),
                "action_id": action_id,
                "split": "",
                "codec": "",
                "quality_overall": _to_float(row.get("f1")),
                "quality_small": _to_float(row.get("recall_small")),
                "quality_medium": _to_float(row.get("recall_medium")),
                "quality_large": _to_float(row.get("recall_large")),
                "latency_ms": _to_float(cost.get("latency_ms")),
                "payload_bytes": _to_float(cost.get("payload_bytes")),
                "source_quality": row.get("_source_csv", ""),
                "source_cost": "representation_detail" if cost_key in detail_cost else ("phase2_summary" if cost_key in phase2_cost else ""),
            }
        )
    return out


def _rows_from_split_scale(
    paths: Sequence[Path],
    *,
    phase1_cost: Mapping[Tuple[str, str, str, str], Dict[str, float]],
) -> List[Dict[str, Any]]:
    raw_rows = _read_csvs(paths)
    grouped: Dict[Tuple[str, str, str, str, str, str], Dict[str, str]] = defaultdict(dict)
    for row in raw_rows:
        key = (
            str(row.get("source_id", "")),
            str(row.get("img_h", "")),
            str(row.get("img_w", "")),
            str(row.get("split", "")),
            str(row.get("codec", "")),
            str(row.get("payload_layers", "")),
        )
        bucket = str(row.get("bucket", ""))
        grouped[key][bucket] = row

    out: List[Dict[str, Any]] = []
    for key, by_bucket in sorted(grouped.items()):
        device_id, img_h, img_w, split, codec, payload_layers = key
        resolution = f"{img_h}x{img_w}" if img_h and img_w else ""
        cost = phase1_cost.get((device_id, resolution, split, codec), {})
        overall = by_bucket.get("overall", {})
        small = by_bucket.get("small", {})
        medium = by_bucket.get("medium", {})
        large = by_bucket.get("large", {})
        fallback_payload = _to_float(overall.get("payload_compressed_bytes_mean"))
        out.append(
            {
                "candidate_scope": "split_consistency",
                "candidate_id": f"{split}_{codec}",
                "candidate_name": f"{split}+{codec}",
                "device_id": device_id,
                "network_profile": "none",
                "resolution": resolution,
                "img_h": img_h,
                "img_w": img_w,
                "action_id": "",
                "split": split,
                "codec": codec,
                "quality_overall": _to_float(overall.get("match_ratio")),
                "quality_small": _to_float(small.get("match_ratio")),
                "quality_medium": _to_float(medium.get("match_ratio")),
                "quality_large": _to_float(large.get("match_ratio")),
                "latency_ms": _to_float(cost.get("latency_ms")),
                "payload_bytes": _to_float(cost.get("payload_bytes"), fallback_payload),
                "source_quality": overall.get("_source_csv", ""),
                "source_cost": "phase1_candidates" if cost else "split_scale_payload",
            }
        )
    return out


def _normalize(value: float, min_value: float, max_value: float, *, invert: bool = False) -> float:
    if not math.isfinite(value):
        return 0.0
    if max_value <= min_value:
        score = 1.0
    else:
        score = (value - min_value) / (max_value - min_value)
    return 1.0 - score if invert else score


def _winner_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["device_id"]), str(row["network_profile"]), str(row["resolution"]))].append(row)

    out: List[Dict[str, Any]] = []
    for context, candidates in sorted(grouped.items()):
        finite_latency = [float(row["latency_ms"]) for row in candidates if math.isfinite(float(row["latency_ms"]))]
        finite_payload = [float(row["payload_bytes"]) for row in candidates if math.isfinite(float(row["payload_bytes"]))]
        min_latency = min(finite_latency) if finite_latency else 0.0
        max_latency = max(finite_latency) if finite_latency else 1.0
        min_payload = min(finite_payload) if finite_payload else 0.0
        max_payload = max(finite_payload) if finite_payload else 1.0

        def score(row: Dict[str, Any], preference: str) -> float:
            latency = float(row["latency_ms"])
            payload = float(row["payload_bytes"])
            q_overall = float(row["quality_overall"]) if math.isfinite(float(row["quality_overall"])) else 0.0
            q_small = float(row["quality_small"]) if math.isfinite(float(row["quality_small"])) else 0.0
            q_medium = float(row["quality_medium"]) if math.isfinite(float(row["quality_medium"])) else 0.0
            q_large = float(row["quality_large"]) if math.isfinite(float(row["quality_large"])) else 0.0
            latency_score = _normalize(latency, min_latency, max_latency, invert=True)
            payload_score = _normalize(payload, min_payload, max_payload, invert=True)
            if preference == "latency-first":
                return latency_score + 0.05 * q_overall
            if preference == "small-object-first":
                return 0.65 * q_small + 0.20 * q_overall + 0.10 * latency_score + 0.05 * payload_score
            return 0.45 * q_overall + 0.25 * q_small + 0.10 * q_medium + 0.10 * q_large + 0.05 * latency_score + 0.05 * payload_score

        for preference in ("latency-first", "small-object-first", "balanced-detection"):
            winner = max(
                candidates,
                key=lambda row: (
                    score(row, preference),
                    float(row["quality_overall"]) if math.isfinite(float(row["quality_overall"])) else -1.0,
                    -(float(row["latency_ms"]) if math.isfinite(float(row["latency_ms"])) else 1e12),
                    str(row["candidate_id"]),
                ),
            )
            out.append(
                {
                    "preference": preference,
                    "device_id": context[0],
                    "network_profile": context[1],
                    "resolution": context[2],
                    "candidate_id": winner["candidate_id"],
                    "candidate_name": winner["candidate_name"],
                    "candidate_scope": winner["candidate_scope"],
                    "quality_overall": winner["quality_overall"],
                    "quality_small": winner["quality_small"],
                    "quality_medium": winner["quality_medium"],
                    "quality_large": winner["quality_large"],
                    "latency_ms": winner["latency_ms"],
                    "payload_bytes": winner["payload_bytes"],
                    "score": score(winner, preference),
                }
            )
    return out


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _fmt(row.get(field, "")) for field in fields})


def main() -> None:
    args = _parse_args()
    phase1_cost = _build_phase1_cost_index(args.phase1_candidates_csv)
    phase2_cost = _build_phase2_cost_index(args.phase2_summary_csv)
    detail_cost = _build_detail_cost_index(args.representation_detail_csv)

    rows: List[Dict[str, Any]] = []
    rows.extend(_rows_from_scale_gt(args.scale_gt_csv, phase2_cost=phase2_cost, detail_cost=detail_cost))
    rows.extend(_rows_from_split_scale(args.split_scale_csv, phase1_cost=phase1_cost))
    if not rows:
        raise RuntimeError("No representation rows were built. Provide --scale-gt-csv and/or --split-scale-csv.")

    representation_csv = args.output_dir / "representation_payload_latency_quality.csv"
    winner_csv = args.output_dir / "task_aware_winner_map.csv"
    _write_csv(representation_csv, REPRESENTATION_FIELDS, rows)
    _write_csv(winner_csv, WINNER_FIELDS, _winner_rows(rows))

    print("=" * 96)
    print(f"representation_rows={len(rows)}")
    print(f"saved: {representation_csv.resolve()}")
    print(f"saved: {winner_csv.resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
