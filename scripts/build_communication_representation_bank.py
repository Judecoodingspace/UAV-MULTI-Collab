#!/usr/bin/env python3
"""
Build a communication-aware representation bank from backend-fusion deltas.

This is the integration layer between representation-quality experiments and
the swarm selector. It treats B3_TUNED as an optional collaboration action over
the already available local/B0 detection path.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.communication_selector import (  # noqa: E402
    QualityWeights,
    build_records_from_delta_rows,
    decide_collaboration,
    load_delta_rows,
    write_decisions_csv,
    write_records_csv,
)


SWEEP_PRESETS = [
    {
        "preset": "quality_only",
        "lambda_latency": 0.0,
        "lambda_payload": 0.0,
    },
    {
        "preset": "light_cost",
        "lambda_latency": 0.0002,
        "lambda_payload": 0.0000005,
    },
    {
        "preset": "strict_cost",
        "lambda_latency": 0.0005,
        "lambda_payload": 0.0000010,
    },
]


def _parse_args() -> argparse.Namespace:
    default_root = REPO_ROOT / "outputs" / "backend_review" / "20260419_visdrone_b3_tuned_formal_n100"
    parser = argparse.ArgumentParser(
        description="Convert B3_TUNED vs B0 deltas into a communication selector bank."
    )
    parser.add_argument(
        "--delta-csv",
        type=Path,
        default=default_root / "_analysis" / "delta_vs_b0.csv",
        help="Input delta_vs_b0.csv from a backend-fusion formal run.",
    )
    parser.add_argument(
        "--source-action-id",
        type=str,
        default="B3",
        help="Action id in delta CSV to promote as the tuned communication action.",
    )
    parser.add_argument("--output-action-id", type=str, default="B3_TUNED")
    parser.add_argument(
        "--output-action-name",
        type=str,
        default="proposal_rich_backend_augment_tuned",
    )
    parser.add_argument("--quality-weight-f1", type=float, default=1.0)
    parser.add_argument("--quality-weight-precision", type=float, default=0.0)
    parser.add_argument("--quality-weight-recall", type=float, default=0.0)
    parser.add_argument("--quality-weight-small-recall", type=float, default=0.0)
    parser.add_argument(
        "--lambda-latency",
        type=float,
        default=0.0002,
        help="Utility penalty per extra millisecond.",
    )
    parser.add_argument(
        "--lambda-payload",
        type=float,
        default=0.0000005,
        help="Utility penalty per extra byte.",
    )
    parser.add_argument(
        "--min-utility",
        type=float,
        default=0.0,
        help="Select collaboration only when utility is strictly above this threshold.",
    )
    parser.add_argument(
        "--precision-penalty-weight",
        type=float,
        default=0.0,
        help="Optional utility penalty multiplier for precision drops.",
    )
    parser.add_argument(
        "--min-delta-precision",
        type=float,
        default=float("-inf"),
        help="Optional hard guard on delta_precision.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "communication_selector" / "20260429_visdrone_b3_tuned",
    )
    return parser.parse_args()


def _write_sweep_csv(
    path: Path,
    records,
    *,
    min_utility: float,
    precision_penalty_weight: float,
    min_delta_precision: float,
) -> None:
    fieldnames = [
        "preset",
        "scenario",
        "selected_action_id",
        "trigger_collaboration",
        "predicted_delta_quality",
        "delta_precision",
        "precision_penalty",
        "extra_latency_ms",
        "extra_payload_bytes",
        "lambda_latency",
        "lambda_payload",
        "utility",
        "reason",
    ]
    rows: List[Dict[str, Any]] = []
    for preset in SWEEP_PRESETS:
        for record in records:
            decision = decide_collaboration(
                record,
                lambda_latency=float(preset["lambda_latency"]),
                lambda_payload=float(preset["lambda_payload"]),
                precision_penalty_weight=precision_penalty_weight,
                min_delta_precision=min_delta_precision,
                min_utility=min_utility,
            )
            rows.append(
                {
                    "preset": preset["preset"],
                    "scenario": decision.scenario,
                    "selected_action_id": decision.action_id,
                    "trigger_collaboration": "true" if decision.trigger_collaboration else "false",
                    "predicted_delta_quality": f"{decision.predicted_delta_quality:.6f}",
                    "delta_precision": f"{decision.delta_precision:.6f}",
                    "precision_penalty": f"{decision.precision_penalty:.6f}",
                    "extra_latency_ms": f"{decision.extra_latency_ms:.6f}",
                    "extra_payload_bytes": f"{decision.extra_payload_bytes:.6f}",
                    "lambda_latency": f"{decision.lambda_latency:.8f}",
                    "lambda_payload": f"{decision.lambda_payload:.10f}",
                    "utility": f"{decision.utility:.6f}",
                    "reason": decision.reason,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    delta_csv = args.delta_csv.expanduser().resolve()
    if not delta_csv.is_file():
        raise FileNotFoundError(f"delta CSV not found: {delta_csv}")

    weights = QualityWeights(
        f1=args.quality_weight_f1,
        precision=args.quality_weight_precision,
        recall=args.quality_weight_recall,
        small_recall=args.quality_weight_small_recall,
    )
    records = build_records_from_delta_rows(
        load_delta_rows(delta_csv),
        source_action_id=args.source_action_id,
        output_action_id=args.output_action_id,
        output_action_name=args.output_action_name,
        quality_weights=weights,
    )
    if not records:
        raise RuntimeError(f"No rows matched source action id: {args.source_action_id}")

    decisions = [
        decide_collaboration(
            record,
            lambda_latency=args.lambda_latency,
            lambda_payload=args.lambda_payload,
            precision_penalty_weight=args.precision_penalty_weight,
            min_delta_precision=args.min_delta_precision,
            min_utility=args.min_utility,
        )
        for record in records
    ]

    output_dir = args.output_dir.expanduser().resolve()
    bank_csv = output_dir / "communication_cost_quality_bank.csv"
    decisions_csv = output_dir / "communication_selector_decisions.csv"
    sweep_csv = output_dir / "communication_utility_sweep.csv"
    write_records_csv(bank_csv, records)
    write_decisions_csv(decisions_csv, decisions)
    _write_sweep_csv(
        sweep_csv,
        records,
        min_utility=args.min_utility,
        precision_penalty_weight=args.precision_penalty_weight,
        min_delta_precision=args.min_delta_precision,
    )

    trigger_count = sum(1 for item in decisions if item.trigger_collaboration)
    print("=" * 96)
    print(f"input_delta_csv: {delta_csv}")
    print(f"records={len(records)} | triggered={trigger_count}/{len(decisions)}")
    print(
        f"lambda_latency={args.lambda_latency} | lambda_payload={args.lambda_payload} "
        f"| precision_penalty_weight={args.precision_penalty_weight}"
    )
    for decision in decisions:
        print(
            f"{decision.scenario:>14}: selected={decision.action_id:<8} "
            f"utility={decision.utility:+.6f} "
            f"dq={decision.predicted_delta_quality:+.6f} "
            f"dprecision={decision.delta_precision:+.6f} "
            f"ppenalty={decision.precision_penalty:.6f} "
            f"dlat={decision.extra_latency_ms:.3f}ms "
            f"dpayload={decision.extra_payload_bytes:.1f}B"
        )
    print("-" * 96)
    print(f"bank_csv: {bank_csv}")
    print(f"decisions_csv: {decisions_csv}")
    print(f"sweep_csv: {sweep_csv}")
    print("=" * 96)


if __name__ == "__main__":
    main()
