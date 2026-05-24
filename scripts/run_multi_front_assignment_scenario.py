#!/usr/bin/env python3
"""
Run multi-front / multi-back semantic communication assignment.

This script reuses pair-level communication candidates, then compares
independent greedy against capacity-aware greedy and a small exhaustive global
matching oracle under shared back-UAV capacity, payload budget, and deadline
constraints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import load_performance_bank, load_scenario  # noqa: E402
from swarm_selection.communication_assignment import (  # noqa: E402
    AssignmentConstraints,
    AssignmentResult,
    FrontRequest,
    assignment_result_to_summary_row,
    capacity_aware_greedy_assignment,
    global_matching_assignment,
    independent_greedy_assignment,
    realized_assignment_to_row,
)
from swarm_selection.communication_selector import (  # noqa: E402
    ActionGuard,
    PairCommunicationCandidate,
    evaluate_pair_communication_candidates,
    load_communication_cost_quality_bank,
    pair_candidate_to_dict,
)


DEFAULT_ALGORITHMS = [
    "independent_greedy",
    "capacity_aware_greedy",
    "global_matching",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-front semantic communication assignment under shared capacity."
    )
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument(
        "--communication-bank-csv",
        type=Path,
        nargs="+",
        required=True,
        help="One or more communication_cost_quality_bank.csv files.",
    )
    parser.add_argument(
        "--performance-bank-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "swarm_selection" / "performance_bank.csv",
    )
    parser.add_argument("--action-id", nargs="+", default=["B3_TUNED"])
    parser.add_argument(
        "--front-request",
        action="append",
        default=[],
        metavar="FRONT=DEGRADATION",
        help="Override/add front request. Defaults to scenario.assignment.front_requests.",
    )
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=DEFAULT_ALGORITHMS,
        default=DEFAULT_ALGORITHMS,
    )
    parser.add_argument(
        "--pair-mode",
        choices=["auto", "allowed_pairs", "all_directed"],
        default="auto",
    )
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.0)
    parser.add_argument("--min-delta-precision", type=float, default=float("-inf"))
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument("--min-realized-utility", type=float, default=0.0)
    parser.add_argument("--deadline-ms", type=float, default=None)
    parser.add_argument("--default-back-capacity", type=int, default=None)
    parser.add_argument(
        "--back-capacity",
        action="append",
        default=[],
        metavar="BACK=COUNT",
        help="Per-back accepted request capacity for one assignment round.",
    )
    parser.add_argument("--default-back-payload-budget-bytes", type=float, default=None)
    parser.add_argument(
        "--back-payload-budget",
        action="append",
        default=[],
        metavar="BACK=BYTES",
        help="Per-back aggregate metadata payload budget for one assignment round.",
    )
    parser.add_argument(
        "--action-min-delta-precision",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
    )
    parser.add_argument(
        "--action-min-delta-recall",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
    )
    parser.add_argument(
        "--action-min-delta-small-recall",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
    )
    parser.add_argument(
        "--action-min-predicted-quality",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
    )
    parser.add_argument(
        "--action-min-utility",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
    )
    parser.add_argument("--monte-carlo-runs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def _parse_string_map(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"Expected non-empty KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def _parse_int_map(items: Sequence[str]) -> Dict[str, int]:
    return {key: int(value) for key, value in _parse_string_map(items).items()}


def _parse_float_map(items: Sequence[str]) -> Dict[str, float]:
    return {key: float(value) for key, value in _parse_string_map(items).items()}


def _load_raw_scenario(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _front_requests(raw_scenario: Mapping[str, Any], cli_items: Sequence[str]) -> List[FrontRequest]:
    if cli_items:
        return [
            FrontRequest(front_uav_id=front_id, degradation_scenario=degradation)
            for front_id, degradation in _parse_string_map(cli_items).items()
        ]
    assignment = raw_scenario.get("assignment", {})
    raw_requests = assignment.get("front_requests", []) if isinstance(assignment, dict) else []
    requests = []
    for item in raw_requests:
        requests.append(
            FrontRequest(
                front_uav_id=str(item["front_uav_id"]),
                degradation_scenario=str(item["degradation_scenario"]),
            )
        )
    if not requests:
        raise ValueError("No front requests supplied via --front-request or scenario.assignment.front_requests")
    return requests


def _constraints(raw_scenario: Mapping[str, Any], args: argparse.Namespace) -> AssignmentConstraints:
    assignment = raw_scenario.get("assignment", {})
    if not isinstance(assignment, dict):
        assignment = {}
    default_capacity = (
        args.default_back_capacity
        if args.default_back_capacity is not None
        else int(assignment.get("default_back_capacity", 1))
    )
    back_capacities = {
        str(key): int(value)
        for key, value in dict(assignment.get("back_capacities", {})).items()
    }
    back_capacities.update(_parse_int_map(args.back_capacity))

    default_payload_budget = (
        args.default_back_payload_budget_bytes
        if args.default_back_payload_budget_bytes is not None
        else float(assignment.get("default_back_payload_budget_bytes", math.inf))
    )
    back_payload_budgets = {
        str(key): float(value)
        for key, value in dict(assignment.get("back_payload_budget_bytes", {})).items()
    }
    back_payload_budgets.update(_parse_float_map(args.back_payload_budget))

    deadline_ms = (
        args.deadline_ms
        if args.deadline_ms is not None
        else float(assignment.get("deadline_ms", math.inf))
    )
    return AssignmentConstraints(
        default_back_capacity=default_capacity,
        back_capacities=back_capacities,
        default_back_payload_budget_bytes=default_payload_budget,
        back_payload_budget_bytes=back_payload_budgets,
        deadline_ms=deadline_ms,
        min_realized_utility=args.min_realized_utility,
    )


def _build_action_guards(args: argparse.Namespace) -> Dict[str, ActionGuard]:
    min_delta_precision = _parse_float_map(args.action_min_delta_precision)
    min_delta_recall = _parse_float_map(args.action_min_delta_recall)
    min_delta_small_recall = _parse_float_map(args.action_min_delta_small_recall)
    min_predicted_quality = _parse_float_map(args.action_min_predicted_quality)
    min_utility = _parse_float_map(args.action_min_utility)
    action_ids = set()
    for mapping in (
        min_delta_precision,
        min_delta_recall,
        min_delta_small_recall,
        min_predicted_quality,
        min_utility,
    ):
        action_ids.update(mapping)
    return {
        action_id: ActionGuard(
            min_delta_precision=min_delta_precision.get(action_id, -math.inf),
            min_delta_recall=min_delta_recall.get(action_id, -math.inf),
            min_delta_small_recall=min_delta_small_recall.get(action_id, -math.inf),
            min_predicted_delta_quality=min_predicted_quality.get(action_id, -math.inf),
            min_utility=min_utility.get(action_id, -math.inf),
        )
        for action_id in action_ids
    }


def _weighted_state_choice(uav, rng: random.Random) -> int:
    if not uav.occupancy_probs:
        return int(uav.occupancy_state)
    total = sum(uav.occupancy_probs.values())
    draw = rng.random() * total
    running = 0.0
    for state, prob in sorted(uav.occupancy_probs.items()):
        running += prob
        if draw <= running:
            return int(state)
    return int(next(reversed(sorted(uav.occupancy_probs))))


def _scenario_with_sampled_states(scenario, rng: random.Random):
    return replace(
        scenario,
        uavs=tuple(
            replace(uav, occupancy_state=_weighted_state_choice(uav, rng))
            for uav in scenario.uavs
        ),
    )


def _build_candidates(
    *,
    scenario,
    performance_bank,
    communication_records,
    front_requests: Sequence[FrontRequest],
    action_ids: Sequence[str],
    action_guards: Mapping[str, ActionGuard],
    args: argparse.Namespace,
) -> List[PairCommunicationCandidate]:
    candidates: List[PairCommunicationCandidate] = []
    for request in front_requests:
        for action_id in action_ids:
            candidates.extend(
                evaluate_pair_communication_candidates(
                    scenario=scenario,
                    performance_bank=performance_bank,
                    communication_records=communication_records,
                    degradation_scenario=request.degradation_scenario,
                    action_id=action_id,
                    lambda_latency=args.lambda_latency,
                    lambda_payload=args.lambda_payload,
                    precision_penalty_weight=args.precision_penalty_weight,
                    min_delta_precision=args.min_delta_precision,
                    min_utility=args.min_utility,
                    action_guards=action_guards,
                    pair_mode=args.pair_mode,
                    front_uav_id=request.front_uav_id,
                )
            )
    return candidates


def _run_algorithms(
    *,
    scenario_id: str,
    front_requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    algorithms: Sequence[str],
    min_utility: float,
) -> List[AssignmentResult]:
    results: List[AssignmentResult] = []
    for algorithm in algorithms:
        if algorithm == "independent_greedy":
            results.append(
                independent_greedy_assignment(
                    scenario_id=scenario_id,
                    front_requests=front_requests,
                    candidates=candidates,
                    constraints=constraints,
                    min_utility=min_utility,
                )
            )
        elif algorithm == "capacity_aware_greedy":
            results.append(
                capacity_aware_greedy_assignment(
                    scenario_id=scenario_id,
                    front_requests=front_requests,
                    candidates=candidates,
                    constraints=constraints,
                    min_utility=min_utility,
                )
            )
        elif algorithm == "global_matching":
            results.append(
                global_matching_assignment(
                    scenario_id=scenario_id,
                    front_requests=front_requests,
                    candidates=candidates,
                    constraints=constraints,
                    min_utility=min_utility,
                )
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm!r}")
    return results


def _infer_fieldnames(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = _infer_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(results: Sequence[AssignmentResult]) -> List[dict[str, str]]:
    global_utility = None
    for result in results:
        if result.algorithm == "global_matching":
            global_utility = result.total_realized_utility
            break
    rows = []
    for result in results:
        row = assignment_result_to_summary_row(result)
        if global_utility is not None:
            row["regret_vs_global"] = f"{global_utility - result.total_realized_utility:.6f}"
        rows.append(row)
    return rows


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _json_float(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _mc_aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> List[dict[str, str]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    out = []
    for algorithm, items in sorted(grouped.items()):
        out.append(
            {
                "algorithm": algorithm,
                "sample_count": str(len(items)),
                "mean_total_realized_utility": f"{_mean(float(item['total_realized_utility']) for item in items):.6f}",
                "mean_accepted_count": f"{_mean(float(item['accepted_count']) for item in items):.6f}",
                "mean_capacity_violation_count": f"{_mean(float(item['capacity_violation_count']) for item in items):.6f}",
                "mean_deadline_miss_count": f"{_mean(float(item['deadline_miss_count']) for item in items):.6f}",
                "mean_link_budget_violation_count": f"{_mean(float(item['link_budget_violation_count']) for item in items):.6f}",
                "mean_regret_vs_global": f"{_mean(float(item['regret_vs_global']) for item in items if str(item['regret_vs_global'])):.6f}",
            }
        )
    return out


def main() -> None:
    args = _parse_args()
    scenario_path = args.scenario.expanduser().resolve()
    raw_scenario = _load_raw_scenario(scenario_path)
    scenario = load_scenario(scenario_path)
    performance_bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    communication_records = []
    for bank_csv in args.communication_bank_csv:
        communication_records.extend(load_communication_cost_quality_bank(bank_csv.expanduser().resolve()))

    front_requests = _front_requests(raw_scenario, args.front_request)
    constraints = _constraints(raw_scenario, args)
    action_guards = _build_action_guards(args)

    candidates = _build_candidates(
        scenario=scenario,
        performance_bank=performance_bank,
        communication_records=communication_records,
        front_requests=front_requests,
        action_ids=args.action_id,
        action_guards=action_guards,
        args=args,
    )
    results = _run_algorithms(
        scenario_id=scenario.scenario_id,
        front_requests=front_requests,
        candidates=candidates,
        constraints=constraints,
        algorithms=args.algorithm,
        min_utility=args.min_utility,
    )

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_csv = out_dir / "assignment_candidate_detail.csv"
    detail_csv = out_dir / "assignment_selection_detail.csv"
    summary_csv = out_dir / "assignment_summary.csv"
    config_json = out_dir / "assignment_run_config.json"

    _write_csv(candidate_csv, [pair_candidate_to_dict(candidate) for candidate in candidates])
    _write_csv(
        detail_csv,
        [
            realized_assignment_to_row(assignment)
            for result in results
            for assignment in result.assignments
        ],
    )
    summary_rows = _summary_rows(results)
    _write_csv(summary_csv, summary_rows)

    mc_rows: List[dict[str, str]] = []
    if args.monte_carlo_runs > 0:
        rng = random.Random(args.seed)
        for sample_idx in range(args.monte_carlo_runs):
            sampled = _scenario_with_sampled_states(scenario, rng)
            sample_candidates = _build_candidates(
                scenario=sampled,
                performance_bank=performance_bank,
                communication_records=communication_records,
                front_requests=front_requests,
                action_ids=args.action_id,
                action_guards=action_guards,
                args=args,
            )
            sample_results = _run_algorithms(
                scenario_id=sampled.scenario_id,
                front_requests=front_requests,
                candidates=sample_candidates,
                constraints=constraints,
                algorithms=args.algorithm,
                min_utility=args.min_utility,
            )
            for row in _summary_rows(sample_results):
                row = dict(row)
                row["sample_idx"] = str(sample_idx)
                mc_rows.append(row)
        _write_csv(out_dir / "monte_carlo_assignment_summary.csv", mc_rows)
        _write_csv(out_dir / "monte_carlo_algorithm_summary.csv", _mc_aggregate_rows(mc_rows))

    config_payload = {
        "scenario": str(scenario_path),
        "scenario_id": scenario.scenario_id,
        "front_requests": [request.__dict__ for request in front_requests],
        "action_ids": list(args.action_id),
        "algorithms": list(args.algorithm),
        "constraints": {
            "default_back_capacity": constraints.default_back_capacity,
            "back_capacities": dict(constraints.back_capacities or {}),
            "default_back_payload_budget_bytes": _json_float(constraints.default_back_payload_budget_bytes),
            "back_payload_budget_bytes": dict(constraints.back_payload_budget_bytes or {}),
            "deadline_ms": _json_float(constraints.deadline_ms),
            "min_realized_utility": constraints.min_realized_utility,
        },
        "lambda_latency": args.lambda_latency,
        "lambda_payload": args.lambda_payload,
        "precision_penalty_weight": args.precision_penalty_weight,
        "min_delta_precision": _json_float(args.min_delta_precision),
        "min_utility": args.min_utility,
        "action_guards": {
            action_id: {
                "min_delta_precision": _json_float(guard.min_delta_precision),
                "min_delta_recall": _json_float(guard.min_delta_recall),
                "min_delta_small_recall": _json_float(guard.min_delta_small_recall),
                "min_predicted_delta_quality": _json_float(guard.min_predicted_delta_quality),
                "min_utility": _json_float(guard.min_utility),
            }
            for action_id, guard in action_guards.items()
        },
        "monte_carlo_runs": args.monte_carlo_runs,
        "seed": args.seed,
        "outputs": {
            "assignment_candidate_detail": str(candidate_csv),
            "assignment_selection_detail": str(detail_csv),
            "assignment_summary": str(summary_csv),
        },
    }
    config_json.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print("=" * 96)
    print(f"scenario: {scenario.scenario_id}")
    print(f"front_requests: {', '.join(f'{r.front_uav_id}={r.degradation_scenario}' for r in front_requests)}")
    print(f"actions: {','.join(args.action_id)}")
    print(f"algorithms: {','.join(args.algorithm)}")
    print("-" * 96)
    for row in summary_rows:
        print(
            f"{row['algorithm']:<24} accepted={row['accepted_count']}/{row['request_count']} "
            f"realized_utility={float(row['total_realized_utility']):+.6f} "
            f"regret={row['regret_vs_global']} "
            f"capacity_violations={row['capacity_violation_count']} "
            f"deadline_misses={row['deadline_miss_count']}"
        )
    print("-" * 96)
    print(f"candidate_csv: {candidate_csv}")
    print(f"detail_csv: {detail_csv}")
    print(f"summary_csv: {summary_csv}")
    if args.monte_carlo_runs > 0:
        print(f"monte_carlo_summary: {out_dir / 'monte_carlo_assignment_summary.csv'}")
        print(f"monte_carlo_aggregate: {out_dir / 'monte_carlo_algorithm_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
