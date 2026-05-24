#!/usr/bin/env python3
"""
Run one-step communication-aware semantic-fusion selection for a fleet scenario.

The selector treats B3_TUNED as an optional collaboration action above local
detection. For a given degradation scenario it evaluates front-back UAV pairs
with A2A link serialization delay and front/back queue delay, then selects
either local_only or B3_TUNED routed to a specific back UAV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import load_performance_bank, load_scenario  # noqa: E402
from swarm_selection.communication_selector import (  # noqa: E402
    evaluate_pair_communication_candidates,
    load_communication_cost_quality_bank,
    pair_candidate_to_dict,
    select_pair_communication_action,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select whether and where to send B3_TUNED semantic metadata."
    )
    parser.add_argument("--scenario", type=Path, required=True, help="Fleet scenario JSON path.")
    parser.add_argument(
        "--communication-bank-csv",
        type=Path,
        nargs="+",
        default=[
            REPO_ROOT
            / "outputs"
            / "communication_selector"
            / "20260429_visdrone_b3_tuned"
            / "communication_cost_quality_bank.csv"
        ],
        help="Communication cost-quality bank generated from B3_TUNED deltas.",
    )
    parser.add_argument(
        "--performance-bank-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "swarm_selection" / "performance_bank.csv",
        help="Phase-2 performance bank used for queue service estimates.",
    )
    parser.add_argument(
        "--degradation-scenario",
        type=str,
        required=True,
        help="Degradation scenario key, e.g. occlusion, fog, mixed.",
    )
    parser.add_argument("--action-id", nargs="+", default=["B3_TUNED"])
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.0)
    parser.add_argument("--min-delta-precision", type=float, default=float("-inf"))
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument(
        "--pair-mode",
        choices=["auto", "allowed_pairs", "all_directed"],
        default="auto",
        help="auto uses collaboration.allowed_pairs when present, otherwise all directed UAV pairs.",
    )
    parser.add_argument(
        "--front-uav-id",
        type=str,
        default="",
        help="Optional front UAV filter. Defaults to scenario.selected_uav_id or all front UAVs.",
    )
    parser.add_argument("--back-uav-id", type=str, default="", help="Optional back UAV filter.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "communication_selector" / "scenario_pair_selection",
    )
    return parser.parse_args()


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _finite_or_none(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return value


def main() -> None:
    args = _parse_args()
    scenario = load_scenario(args.scenario.expanduser().resolve())
    performance_bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    communication_records = []
    for bank_csv in args.communication_bank_csv:
        communication_records.extend(load_communication_cost_quality_bank(bank_csv.expanduser().resolve()))

    candidates = []
    for action_id in args.action_id:
        candidates.extend(
            evaluate_pair_communication_candidates(
                scenario=scenario,
                performance_bank=performance_bank,
                communication_records=communication_records,
                degradation_scenario=args.degradation_scenario,
                action_id=action_id,
                lambda_latency=args.lambda_latency,
                lambda_payload=args.lambda_payload,
                precision_penalty_weight=args.precision_penalty_weight,
                min_delta_precision=args.min_delta_precision,
                min_utility=args.min_utility,
                pair_mode=args.pair_mode,
                front_uav_id=args.front_uav_id,
                back_uav_id=args.back_uav_id,
            )
        )
    if not candidates:
        raise RuntimeError("No front-back communication candidates were generated.")

    selection = select_pair_communication_action(
        scenario_id=scenario.scenario_id,
        degradation_scenario=args.degradation_scenario,
        candidates=candidates,
        min_utility=args.min_utility,
    )

    out_dir = args.output_dir.expanduser().resolve() / scenario.scenario_id / args.degradation_scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_csv = out_dir / "communication_pair_candidates.csv"
    selection_json = out_dir / "communication_selection_result.json"
    _write_csv(candidate_csv, [pair_candidate_to_dict(candidate) for candidate in candidates])
    payload = {
        "scenario_id": selection.scenario_id,
        "degradation_scenario": selection.degradation_scenario,
        "selected_action_id": selection.selected_action_id,
        "selected_action_name": selection.selected_action_name,
        "selected_front_uav_id": selection.selected_front_uav_id,
        "selected_back_uav_id": selection.selected_back_uav_id,
        "selected_utility": _finite_or_none(selection.selected_utility),
        "lambda_latency": args.lambda_latency,
        "lambda_payload": args.lambda_payload,
        "precision_penalty_weight": args.precision_penalty_weight,
        "min_delta_precision": args.min_delta_precision,
        "action_ids": args.action_id,
        "pair_mode": args.pair_mode,
        "candidate_count": len(candidates),
        "candidates": [asdict(candidate) for candidate in candidates],
    }
    selection_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 96)
    print(f"scenario: {scenario.scenario_id}")
    print(f"degradation_scenario: {args.degradation_scenario}")
    print(f"action_ids: {','.join(args.action_id)}")
    print(
        f"selected: action={selection.selected_action_id} "
        f"front={selection.selected_front_uav_id} back={selection.selected_back_uav_id} "
        f"utility={selection.selected_utility:+.6f}"
    )
    print("-" * 96)
    for candidate in sorted(
        candidates,
        key=lambda item: (
            not item.feasible,
            -item.utility if math.isfinite(item.utility) else float("inf"),
            item.front_uav_id,
            item.back_uav_id,
        ),
    ):
        utility = "nan" if not math.isfinite(candidate.utility) else f"{candidate.utility:+.6f}"
        latency = "nan" if not math.isfinite(candidate.pair_extra_latency_ms) else f"{candidate.pair_extra_latency_ms:.3f}"
        print(
            f"{candidate.action_id} {candidate.front_uav_id}->{candidate.back_uav_id} "
            f"utility={utility} trigger={candidate.trigger_collaboration} "
            f"lat={latency}ms tx={candidate.front_to_back_tx_ms:.3f}ms "
            f"fq={candidate.front_queue_delay_ms:.3f}ms bq={candidate.back_queue_delay_ms:.3f}ms "
            f"net={candidate.front_to_back_network_profile} rate={candidate.front_to_back_rate_mbps:.2f}Mbps"
        )
    print("-" * 96)
    print(f"candidate_csv: {candidate_csv}")
    print(f"selection_json: {selection_json}")
    print("=" * 96)


if __name__ == "__main__":
    main()
