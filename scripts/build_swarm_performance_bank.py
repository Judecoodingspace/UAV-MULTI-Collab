#!/usr/bin/env python3
"""
Build a reusable single-UAV performance bank for later multi-UAV selection.

This script sits one layer above phase-2: it aggregates measured action latency
from one or more suite roots, then merges optional GT metrics so later
scenario-level selection can reuse the same empirical primitive table.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import build_phase2_execution_report as phase2_report


OUTPUT_FIELDS = [
    "sender_device_id",
    "receiver_device_id",
    "network_profile",
    "sender_load_profile",
    "sender_load_kind",
    "sender_load_target_util",
    "sender_load_pattern",
    "receiver_load_profile",
    "receiver_load_kind",
    "receiver_load_target_util",
    "receiver_load_pattern",
    "action_id",
    "action_name",
    "e2e_mean_ms",
    "e2e_p95_ms",
    "completed_ok_rate",
    "strict_pass_rate",
    "preprocess_mean_ms_sender",
    "prefix_mean_ms_sender",
    "encode_mean_ms_sender",
    "tx_mean_ms_uplink",
    "decode_mean_ms_receiver",
    "infer_mean_ms_receiver",
    "post_mean_ms_receiver",
    "return_mean_ms_downlink",
    "sender_energy_j",
    "receiver_energy_j",
    "total_energy_j",
    "gt_precision",
    "gt_recall",
    "gt_f1",
    "gt_ap50",
]


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build a performance bank from measured phase-2 outputs.")
    parser.add_argument(
        "--suite-root",
        type=Path,
        nargs="+",
        action="append",
        required=True,
        help="One or more suite roots that contain phase2_detail.csv files.",
    )
    parser.add_argument(
        "--gt-csv",
        type=Path,
        nargs="+",
        action="append",
        default=[],
        help="Optional GT evaluation CSVs from eval_phase2_car_with_gt.py.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=repo_root / "outputs" / "swarm_selection" / "performance_bank.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--latency-budget-ms",
        type=float,
        default=500.0,
        help="Passed through to phase-2 summarization for consistent aggregation.",
    )
    return parser.parse_args()


def _flatten_path_groups(groups: Sequence[Sequence[Path]]) -> List[Path]:
    flat: List[Path] = []
    for group in groups:
        for item in group:
            flat.append(item)
    return flat


def _discover_detail_csvs(suite_roots: Sequence[Path]) -> List[Path]:
    paths: List[Path] = []
    seen = set()
    for suite_root in suite_roots:
        resolved = suite_root.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"suite_root not found: {resolved}")
        for path in sorted(resolved.rglob("phase2_detail.csv")):
            if "_analysis" in path.parts:
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            paths.append(path.resolve())
    if not paths:
        raise RuntimeError("No phase2_detail.csv files found under the provided suite roots.")
    return paths


def _load_gt_index(paths: Sequence[Path]) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    gt_index: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"GT csv not found: {resolved}")
        grouped: Dict[Tuple[str, str, str], List[Dict[str, float]]] = defaultdict(list)
        with resolved.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (
                    str(row["sender_device_id"]),
                    str(row["network_profile"]),
                    str(row["action_id"]),
                )
                precision = row.get("precision", row.get("gt_precision", ""))
                recall = row.get("recall", row.get("gt_recall", ""))
                f1 = row.get("f1", row.get("gt_f1", ""))
                ap50 = row.get("ap50", row.get("gt_ap50", ""))
                grouped[key].append(
                    {
                        "precision": float(precision),
                        "recall": float(recall),
                        "f1": float(f1),
                        "ap50": float(ap50),
                    }
                )
        for key, rows in grouped.items():
            if key in gt_index:
                continue
            gt_index[key] = {
                metric: sum(item[metric] for item in rows) / len(rows)
                for metric in ("precision", "recall", "f1", "ap50")
            }
    return gt_index


def _build_summary_rows(detail_paths: Sequence[Path], latency_budget_ms: float) -> List[Dict[str, str]]:
    detail_rows = phase2_report._load_detail_rows(detail_paths)
    grouped = phase2_report._group_detail_rows(detail_rows)
    summary_rows: List[Dict[str, str]] = []
    for key, rows in grouped.items():
        summary_rows.append(phase2_report._summarize_group(*key, rows, latency_budget_ms))
    expanded = phase2_report._expand_local_summaries(summary_rows)
    return phase2_report._sort_summary_rows(expanded)


def _merge_rows(summary_rows: Sequence[Dict[str, str]], gt_index: Mapping[Tuple[str, str, str], Dict[str, float]]) -> List[Dict[str, Any]]:
    out_rows: List[Dict[str, Any]] = []
    for row in summary_rows:
        gt = gt_index.get((row["sender_device_id"], row["network_profile"], row["action_id"]), {})
        if not gt:
            gt = gt_index.get((row["sender_device_id"], "none", row["action_id"]), {})
        out_rows.append(
            {
                "sender_device_id": row["sender_device_id"],
                "receiver_device_id": row["receiver_device_id"],
                "network_profile": row["network_profile"],
                "sender_load_profile": row["sender_load_profile"],
                "sender_load_kind": row["sender_load_kind"],
                "sender_load_target_util": row["sender_load_target_util"],
                "sender_load_pattern": row["sender_load_pattern"],
                "receiver_load_profile": row["receiver_load_profile"],
                "receiver_load_kind": row["receiver_load_kind"],
                "receiver_load_target_util": row["receiver_load_target_util"],
                "receiver_load_pattern": row["receiver_load_pattern"],
                "action_id": row["action_id"],
                "action_name": row["action_name"],
                "e2e_mean_ms": row["e2e_mean_ms"],
                "e2e_p95_ms": row["e2e_p95_ms"],
                "completed_ok_rate": row["completed_ok_rate"],
                "strict_pass_rate": row["strict_pass_rate"],
                "preprocess_mean_ms_sender": row["preprocess_mean_ms_sender"],
                "prefix_mean_ms_sender": row["prefix_mean_ms_sender"],
                "encode_mean_ms_sender": row["encode_mean_ms_sender"],
                "tx_mean_ms_uplink": row["tx_mean_ms_uplink"],
                "decode_mean_ms_receiver": row["decode_mean_ms_receiver"],
                "infer_mean_ms_receiver": row["infer_mean_ms_receiver"],
                "post_mean_ms_receiver": row["post_mean_ms_receiver"],
                "return_mean_ms_downlink": row["return_mean_ms_downlink"],
                "sender_energy_j": row.get("sender_energy_j_mean", ""),
                "receiver_energy_j": row.get("receiver_energy_j_mean", ""),
                "total_energy_j": row.get("total_energy_j_mean", ""),
                "gt_precision": "" if "precision" not in gt else f"{gt['precision']:.6f}",
                "gt_recall": "" if "recall" not in gt else f"{gt['recall']:.6f}",
                "gt_f1": "" if "f1" not in gt else f"{gt['f1']:.6f}",
                "gt_ap50": "" if "ap50" not in gt else f"{gt['ap50']:.6f}",
            }
        )
    return out_rows


def main() -> None:
    args = _parse_args()
    suite_roots = _flatten_path_groups(args.suite_root)
    gt_csvs = _flatten_path_groups(args.gt_csv)
    detail_paths = _discover_detail_csvs(suite_roots)
    gt_index = _load_gt_index(gt_csvs)
    summary_rows = _build_summary_rows(detail_paths, latency_budget_ms=args.latency_budget_ms)
    bank_rows = _merge_rows(summary_rows, gt_index)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(bank_rows)

    print("=" * 96)
    print(f"detail_csv_count={len(detail_paths)} | gt_csv_count={len(gt_csvs)}")
    print(f"bank_rows={len(bank_rows)}")
    print(f"saved: {args.output_csv.resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
