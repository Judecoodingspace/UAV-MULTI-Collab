#!/usr/bin/env python3
"""
Offline threshold sweep for B3 proposal-rich backend augmentation.

The sweep reuses previously saved candidate_detail.csv files. This avoids
re-running YOLO inference because B3 threshold changes only affect backend
proposal fusion and augmentation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.backend_review import (  # noqa: E402
    CandidateBox,
    augment_candidates,
    candidates_to_json,
    parse_detection_json,
)


REVIEW_FIELDS = [
    "sender_device_id",
    "receiver_device_id",
    "network_profile",
    "action_id",
    "action_name",
    "reference_action_id",
    "image_name",
    "run_idx",
    "strategy_id",
    "strategy_name",
    "backend_review_enabled",
    "virtual_uav_count",
    "degradation_scenario",
    "split",
    "codec",
    "img_h",
    "img_w",
    "device",
    "e2e_total_ms",
    "backend_review_ms",
    "payload_json_bytes",
    "payload_feature_compressed_bytes",
    "transmission_payload_bytes",
    "candidate_num_det",
    "candidate_detections_json",
    "review_cluster_json",
]


SCENARIO_ORDER = [
    "clean",
    "blur_heavy",
    "dark_heavy",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
]


@dataclass(frozen=True)
class SweepSetting:
    setting_id: str
    cluster_iou_thres: float
    center_dist_diag_factor: float
    multi_source_score_thres: float
    min_support_sources: int
    support_bonus_per_extra_source: float
    conflict_iou_thres: float

    @property
    def action_id(self) -> str:
        return f"B3_{self.setting_id}"

    @property
    def action_name(self) -> str:
        return (
            "proposal_rich_backend_augment"
            f"_score{self.multi_source_score_thres:.2f}"
            f"_cluster{self.cluster_iou_thres:.2f}"
            f"_center{self.center_dist_diag_factor:.2f}"
            f"_conflict{self.conflict_iou_thres:.2f}"
            f"_support{self.min_support_sources}"
        )


def _parse_float_list(text: str) -> List[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError(f"empty float list: {text!r}")
    return values


def _parse_int_list(text: str) -> List[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError(f"empty int list: {text!r}")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline B3 backend threshold sweep from candidate_detail.csv files.")
    parser.add_argument("--source-root", type=Path, required=True, help="Root containing per-scenario candidate_detail.csv files.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="*", default=SCENARIO_ORDER)
    parser.add_argument("--gt-yolo-dir", type=Path, required=True)
    parser.add_argument("--gt-split", type=str, default="val")
    parser.add_argument("--gt-category-id", type=int, default=3)
    parser.add_argument("--pred-class-id", type=int, default=3)
    parser.add_argument("--eval-score-thres", type=float, default=0.25)
    parser.add_argument("--eval-iou-thres", type=float, default=0.5)
    parser.add_argument("--cluster-iou-values", type=_parse_float_list, default=_parse_float_list("0.30,0.50"))
    parser.add_argument("--center-dist-values", type=_parse_float_list, default=_parse_float_list("0.30,0.40,0.50"))
    parser.add_argument(
        "--multi-source-score-values",
        type=_parse_float_list,
        default=_parse_float_list("0.15,0.20,0.25,0.30,0.35"),
    )
    parser.add_argument("--conflict-iou-values", type=_parse_float_list, default=_parse_float_list("0.30,0.40,0.50"))
    parser.add_argument("--min-support-values", type=_parse_int_list, default=_parse_int_list("2"))
    parser.add_argument("--support-bonus-per-extra-source", type=float, default=0.05)
    parser.add_argument("--include-b0", action="store_true", default=True)
    parser.add_argument("--non-fog-only", action="store_true", default=True)
    return parser.parse_args()


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _format_float(value: Any) -> str:
    val = _finite_float(value)
    if not math.isfinite(val):
        return ""
    return f"{val:.6f}"


def _settings(args: argparse.Namespace) -> List[SweepSetting]:
    out: List[SweepSetting] = []
    idx = 1
    for cluster_iou, center_dist, score_thres, conflict_iou, min_support in itertools.product(
        args.cluster_iou_values,
        args.center_dist_values,
        args.multi_source_score_values,
        args.conflict_iou_values,
        args.min_support_values,
    ):
        out.append(
            SweepSetting(
                setting_id=f"s{idx:03d}",
                cluster_iou_thres=cluster_iou,
                center_dist_diag_factor=center_dist,
                multi_source_score_thres=score_thres,
                min_support_sources=min_support,
                support_bonus_per_extra_source=args.support_bonus_per_extra_source,
                conflict_iou_thres=conflict_iou,
            )
        )
        idx += 1
    return out


def _group_candidate_rows(rows: Iterable[Dict[str, str]]) -> Dict[tuple[str, str, int], List[Dict[str, str]]]:
    grouped: Dict[tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["image_name"]), str(row["strategy_id"]), int(float(row["run_idx"])))].append(row)
    return grouped


def _identity_row(rows: Sequence[Dict[str, str]]) -> Dict[str, str] | None:
    for row in rows:
        if row.get("virtual_uav_id") == "uav_identity":
            return row
    return rows[0] if rows else None


def _raw_b0_row(row: Dict[str, str]) -> Dict[str, Any]:
    return {
        "sender_device_id": row["sender_device_id"],
        "receiver_device_id": row["receiver_device_id"],
        "network_profile": row["network_profile"],
        "action_id": "B0",
        "action_name": "bbox_only_post_nms",
        "reference_action_id": "B0",
        "image_name": row["image_name"],
        "run_idx": row["run_idx"],
        "strategy_id": "B0",
        "strategy_name": "bbox_only_post_nms",
        "backend_review_enabled": False,
        "virtual_uav_count": 1,
        "degradation_scenario": row.get("degradation_scenario", "clean"),
        "split": row.get("split", ""),
        "codec": row.get("codec", ""),
        "img_h": row["img_h"],
        "img_w": row["img_w"],
        "device": row["device"],
        "e2e_total_ms": row["e2e_total_ms"],
        "backend_review_ms": 0.0,
        "payload_json_bytes": row["transmission_payload_bytes"],
        "payload_feature_compressed_bytes": row["payload_feature_compressed_bytes"],
        "transmission_payload_bytes": row["transmission_payload_bytes"],
        "candidate_num_det": row["candidate_num_det"],
        "candidate_detections_json": row["candidate_detections_json"],
        "review_cluster_json": "",
    }


def _make_b3_row(
    base_row: Dict[str, str],
    proposal_rows: Sequence[Dict[str, str]],
    setting: SweepSetting,
) -> Dict[str, Any]:
    base_candidates = parse_detection_json(
        base_row.get("candidate_detections_json", ""),
        source_id=str(base_row.get("virtual_uav_id", "uav_identity")),
    )
    proposal_candidates: List[CandidateBox] = []
    for row in proposal_rows:
        proposal_candidates.extend(
            parse_detection_json(row.get("candidate_detections_json", ""), source_id=str(row["virtual_uav_id"]))
        )

    t0 = time.perf_counter()
    augmented = augment_candidates(
        base_candidates,
        tuple(proposal_candidates),
        cluster_iou_thres=setting.cluster_iou_thres,
        center_dist_diag_factor=setting.center_dist_diag_factor,
        multi_source_score_thres=setting.multi_source_score_thres,
        min_support_sources=setting.min_support_sources,
        support_bonus_per_extra_source=setting.support_bonus_per_extra_source,
        conflict_iou_thres=setting.conflict_iou_thres,
    )
    review_ms = (time.perf_counter() - t0) * 1000.0

    proposal_latency_ms = max(_finite_float(row["e2e_total_ms"]) for row in proposal_rows) if proposal_rows else 0.0
    source_latency_ms = max(_finite_float(base_row["e2e_total_ms"]), proposal_latency_ms)
    payload_total = sum(int(float(row["transmission_payload_bytes"])) for row in proposal_rows)
    feature_payload = sum(int(float(row.get("payload_feature_compressed_bytes") or 0)) for row in proposal_rows)
    additions = max(0, len(augmented) - len(base_candidates))

    return {
        "sender_device_id": base_row["sender_device_id"],
        "receiver_device_id": base_row["receiver_device_id"],
        "network_profile": base_row["network_profile"],
        "action_id": setting.action_id,
        "action_name": setting.action_name,
        "reference_action_id": "B0",
        "image_name": base_row["image_name"],
        "run_idx": base_row["run_idx"],
        "strategy_id": setting.action_id,
        "strategy_name": setting.action_name,
        "backend_review_enabled": True,
        "virtual_uav_count": len({str(row["virtual_uav_id"]) for row in proposal_rows}),
        "degradation_scenario": base_row.get("degradation_scenario", "clean"),
        "split": base_row.get("split", ""),
        "codec": base_row.get("codec", ""),
        "img_h": base_row["img_h"],
        "img_w": base_row["img_w"],
        "device": base_row["device"],
        "e2e_total_ms": source_latency_ms + review_ms,
        "backend_review_ms": review_ms,
        "payload_json_bytes": payload_total,
        "payload_feature_compressed_bytes": feature_payload,
        "transmission_payload_bytes": payload_total,
        "candidate_num_det": len(augmented),
        "candidate_detections_json": candidates_to_json(augmented),
        "review_cluster_json": json.dumps(
            {
                "mode": "augment_sweep",
                "setting_id": setting.setting_id,
                "base_count": len(base_candidates),
                "final_count": len(augmented),
                "added_count": additions,
                "cluster_iou_thres": setting.cluster_iou_thres,
                "center_dist_diag_factor": setting.center_dist_diag_factor,
                "multi_source_score_thres": setting.multi_source_score_thres,
                "min_support_sources": setting.min_support_sources,
                "support_bonus_per_extra_source": setting.support_bonus_per_extra_source,
                "conflict_iou_thres": setting.conflict_iou_thres,
            },
            ensure_ascii=False,
        ),
    }


def _build_scenario_detail_rows(
    candidate_rows: Sequence[Dict[str, str]],
    settings: Sequence[SweepSetting],
    *,
    include_b0: bool,
) -> List[Dict[str, Any]]:
    grouped = _group_candidate_rows(candidate_rows)
    image_runs = sorted({(image_name, run_idx) for image_name, _, run_idx in grouped.keys()})
    out: List[Dict[str, Any]] = []
    for image_name, run_idx in image_runs:
        b0_identity = _identity_row(grouped.get((image_name, "B0", run_idx), []))
        b1_rows = grouped.get((image_name, "B1", run_idx), [])
        if b0_identity is None or not b1_rows:
            continue
        if include_b0:
            out.append(_raw_b0_row(b0_identity))
        for setting in settings:
            out.append(_make_b3_row(b0_identity, b1_rows, setting))
    return out


def _run_eval(args: argparse.Namespace, detail_csv: Path, output_csv: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_phase2_scale_aware_gt.py"),
        "--detail-csv",
        str(detail_csv),
        "--candidate-json-column",
        "candidate_detections_json",
        "--pred-class-id",
        str(args.pred_class_id),
        "--gt-category-id",
        str(args.gt_category_id),
        "--score-thres",
        str(args.eval_score_thres),
        "--iou-thres",
        str(args.eval_iou_thres),
        "--gt-yolo-dir",
        str(args.gt_yolo_dir),
        "--gt-split",
        str(args.gt_split),
        "--output-csv",
        str(output_csv),
    ]
    subprocess.run(cmd, check=True)


def _setting_rows(settings: Sequence[SweepSetting]) -> List[Dict[str, Any]]:
    return [
        {
            "setting_id": setting.setting_id,
            "action_id": setting.action_id,
            "action_name": setting.action_name,
            "cluster_iou_thres": setting.cluster_iou_thres,
            "center_dist_diag_factor": setting.center_dist_diag_factor,
            "multi_source_score_thres": setting.multi_source_score_thres,
            "min_support_sources": setting.min_support_sources,
            "support_bonus_per_extra_source": setting.support_bonus_per_extra_source,
            "conflict_iou_thres": setting.conflict_iou_thres,
        }
        for setting in settings
    ]


def _load_eval_rows(path: Path, scenario: str, settings_by_action: Dict[str, SweepSetting]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in _read_csv(path):
        action_id = str(row["action_id"])
        setting = settings_by_action.get(action_id)
        rows.append(
            {
                "scenario": scenario,
                "setting_id": setting.setting_id if setting else "baseline",
                "action_id": action_id,
                "action_name": row["action_name"],
                "cluster_iou_thres": setting.cluster_iou_thres if setting else "",
                "center_dist_diag_factor": setting.center_dist_diag_factor if setting else "",
                "multi_source_score_thres": setting.multi_source_score_thres if setting else "",
                "min_support_sources": setting.min_support_sources if setting else "",
                "support_bonus_per_extra_source": setting.support_bonus_per_extra_source if setting else "",
                "conflict_iou_thres": setting.conflict_iou_thres if setting else "",
                "n_samples": row["n_samples"],
                "n_gt": row["n_gt"],
                "tp": row["tp"],
                "fp": row["fp"],
                "fn": row["fn"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "ap50": row["ap50"],
                "n_gt_small": row["n_gt_small"],
                "tp_small": row["tp_small"],
                "fp_small": row["fp_small"],
                "fn_small": row["fn_small"],
                "precision_small": row["precision_small"],
                "recall_small": row["recall_small"],
                "f1_small": row["f1_small"],
                "ap50_small": row["ap50_small"],
            }
        )
    return rows


def _add_deltas(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline_by_scenario = {row["scenario"]: row for row in rows if row["action_id"] == "B0"}
    out: List[Dict[str, Any]] = []
    for row in rows:
        base = baseline_by_scenario.get(row["scenario"])
        new_row = dict(row)
        if base is not None:
            for field in ("precision", "recall", "f1", "ap50", "precision_small", "recall_small", "f1_small", "ap50_small"):
                new_row[f"delta_{field}"] = _format_float(_finite_float(row.get(field)) - _finite_float(base.get(field)))
            for field in ("tp", "fp", "fn", "tp_small", "fp_small", "fn_small"):
                new_row[f"delta_{field}"] = _format_float(_finite_float(row.get(field)) - _finite_float(base.get(field)))
        out.append(new_row)
    return out


def _mean(values: Sequence[float]) -> float:
    vals = [value for value in values if math.isfinite(value)]
    return statistics.mean(vals) if vals else float("nan")


def _aggregate(rows: Sequence[Dict[str, Any]], *, non_fog_only: bool) -> List[Dict[str, Any]]:
    filtered = [
        row
        for row in rows
        if row["action_id"] != "B0" and (not non_fog_only or row["scenario"] != "fog")
    ]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        grouped[str(row["setting_id"])].append(row)

    out: List[Dict[str, Any]] = []
    for setting_id, group in sorted(grouped.items()):
        first = group[0]
        delta_small = [_finite_float(row.get("delta_recall_small")) for row in group]
        delta_recall = [_finite_float(row.get("delta_recall")) for row in group]
        delta_precision = [_finite_float(row.get("delta_precision")) for row in group]
        delta_f1 = [_finite_float(row.get("delta_f1")) for row in group]
        out.append(
            {
                "setting_id": setting_id,
                "action_id": first["action_id"],
                "cluster_iou_thres": first["cluster_iou_thres"],
                "center_dist_diag_factor": first["center_dist_diag_factor"],
                "multi_source_score_thres": first["multi_source_score_thres"],
                "min_support_sources": first["min_support_sources"],
                "support_bonus_per_extra_source": first["support_bonus_per_extra_source"],
                "conflict_iou_thres": first["conflict_iou_thres"],
                "n_scenarios": len(group),
                "mean_precision": _format_float(_mean([_finite_float(row["precision"]) for row in group])),
                "mean_recall": _format_float(_mean([_finite_float(row["recall"]) for row in group])),
                "mean_f1": _format_float(_mean([_finite_float(row["f1"]) for row in group])),
                "mean_recall_small": _format_float(_mean([_finite_float(row["recall_small"]) for row in group])),
                "mean_delta_precision": _format_float(_mean(delta_precision)),
                "mean_delta_recall": _format_float(_mean(delta_recall)),
                "mean_delta_f1": _format_float(_mean(delta_f1)),
                "mean_delta_recall_small": _format_float(_mean(delta_small)),
                "min_delta_recall_small": _format_float(min(delta_small) if delta_small else float("nan")),
                "num_scenarios_small_recall_gain": sum(1 for value in delta_small if value > 0.0),
                "num_scenarios_recall_gain": sum(1 for value in delta_recall if value > 0.0),
                "num_scenarios_f1_gain": sum(1 for value in delta_f1 if value > 0.0),
                "num_scenarios_precision_gain": sum(1 for value in delta_precision if value > 0.0),
            }
        )

    out.sort(
        key=lambda row: (
            _finite_float(row["mean_delta_f1"]),
            _finite_float(row["mean_delta_precision"]),
            _finite_float(row["mean_delta_recall_small"]),
        ),
        reverse=True,
    )
    return out


def main() -> None:
    args = _parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    settings = _settings(args)
    settings_by_action = {setting.action_id: setting for setting in settings}
    _write_csv(
        output_root / "settings.csv",
        _setting_rows(settings),
        [
            "setting_id",
            "action_id",
            "action_name",
            "cluster_iou_thres",
            "center_dist_diag_factor",
            "multi_source_score_thres",
            "min_support_sources",
            "support_bonus_per_extra_source",
            "conflict_iou_thres",
        ],
    )

    all_metric_rows: List[Dict[str, Any]] = []
    for scenario in args.scenarios:
        candidate_csv = source_root / scenario / "candidate_detail.csv"
        if not candidate_csv.is_file():
            raise FileNotFoundError(f"candidate_detail.csv not found for scenario {scenario}: {candidate_csv}")
        scenario_dir = output_root / scenario
        detail_csv = scenario_dir / "backend_review_detail.csv"
        eval_csv = scenario_dir / "scale_aware_gt.csv"

        candidate_rows = _read_csv(candidate_csv)
        review_rows = _build_scenario_detail_rows(candidate_rows, settings, include_b0=args.include_b0)
        _write_csv(detail_csv, review_rows, REVIEW_FIELDS)
        _run_eval(args, detail_csv, eval_csv)
        all_metric_rows.extend(_load_eval_rows(eval_csv, scenario, settings_by_action))

    delta_rows = _add_deltas(all_metric_rows)
    metric_fields = [
        "scenario",
        "setting_id",
        "action_id",
        "action_name",
        "cluster_iou_thres",
        "center_dist_diag_factor",
        "multi_source_score_thres",
        "min_support_sources",
        "support_bonus_per_extra_source",
        "conflict_iou_thres",
        "n_samples",
        "n_gt",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "ap50",
        "n_gt_small",
        "tp_small",
        "fp_small",
        "fn_small",
        "precision_small",
        "recall_small",
        "f1_small",
        "ap50_small",
        "delta_precision",
        "delta_recall",
        "delta_f1",
        "delta_ap50",
        "delta_precision_small",
        "delta_recall_small",
        "delta_f1_small",
        "delta_ap50_small",
        "delta_tp",
        "delta_fp",
        "delta_fn",
        "delta_tp_small",
        "delta_fp_small",
        "delta_fn_small",
    ]
    _write_csv(output_root / "_analysis" / "scenario_metrics.csv", delta_rows, metric_fields)

    aggregate_rows = _aggregate(delta_rows, non_fog_only=args.non_fog_only)
    aggregate_fields = [
        "setting_id",
        "action_id",
        "cluster_iou_thres",
        "center_dist_diag_factor",
        "multi_source_score_thres",
        "min_support_sources",
        "support_bonus_per_extra_source",
        "conflict_iou_thres",
        "n_scenarios",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "mean_recall_small",
        "mean_delta_precision",
        "mean_delta_recall",
        "mean_delta_f1",
        "mean_delta_recall_small",
        "min_delta_recall_small",
        "num_scenarios_small_recall_gain",
        "num_scenarios_recall_gain",
        "num_scenarios_f1_gain",
        "num_scenarios_precision_gain",
    ]
    _write_csv(output_root / "_analysis" / "aggregate_metrics.csv", aggregate_rows, aggregate_fields)

    print("=" * 96)
    print(f"settings={len(settings)} | scenarios={len(args.scenarios)} | non_fog_only={args.non_fog_only}")
    print(f"saved: {output_root / 'settings.csv'}")
    print(f"saved: {output_root / '_analysis' / 'scenario_metrics.csv'}")
    print(f"saved: {output_root / '_analysis' / 'aggregate_metrics.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
