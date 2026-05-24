#!/usr/bin/env python3
"""
Stress sweep for multi-front / multi-back semantic assignment.

The sweep synthesizes small fleet scenarios of different sizes and resource
budgets, then compares independent greedy, capacity-aware greedy, and global
matching on the same communication banks used by the pair selector.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import load_performance_bank  # noqa: E402
from swarm_selection.communication_assignment import (  # noqa: E402
    AssignmentConstraints,
    AssignmentResult,
    FrontRequest,
    capacity_aware_greedy_assignment,
    global_matching_assignment,
    independent_greedy_assignment,
    min_cost_flow_assignment,
)
from swarm_selection.communication_selector import (  # noqa: E402
    ActionGuard,
    PairCommunicationCandidate,
    evaluate_pair_communication_candidates,
    load_communication_cost_quality_bank,
)
from swarm_selection.link_models import LinkModelConfig  # noqa: E402
from swarm_selection.performance_bank import PerformanceBank  # noqa: E402
from swarm_selection.scenario import (  # noqa: E402
    CollaborationPairSpec,
    CollaborationSpec,
    EdgeSpec,
    FleetScenario,
    TaskSpec,
    UavSpec,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260514_002_multi_front_assignment_stress_sweep"
)
DEFAULT_BANKS = [
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260514_001_multi_front_assignment_greedy_failure"
    / "_banks"
    / "b3_tuned"
    / "communication_cost_quality_bank.csv",
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260514_001_multi_front_assignment_greedy_failure"
    / "_banks"
    / "b2_recall"
    / "communication_cost_quality_bank.csv",
]
DEGRADATION_PATTERN = [
    "occlusion",
    "mixed",
    "downscale_0.25",
    "clean",
    "dark_heavy",
    "occlusion",
]
FRONT_POSITIONS = [
    (20.0, 28.0),
    (34.0, -8.0),
    (18.0, -34.0),
    (-24.0, 12.0),
    (-38.0, -18.0),
    (8.0, 44.0),
]
BACK_POSITIONS = [
    (72.0, 0.0),
    (230.0, 120.0),
    (230.0, -120.0),
    (310.0, 0.0),
]
BACK_DEVICE_IDS = [
    "orin_nx_maxn",
    "orin_nx_20w",
    "orin_nx_40w",
    "orin_nx_15w",
]
ALGORITHMS = [
    "independent_greedy",
    "capacity_aware_greedy",
    "global_matching",
    "min_cost_flow",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep multi-front assignment stress parameters."
    )
    parser.add_argument(
        "--communication-bank-csv",
        type=Path,
        nargs="+",
        default=DEFAULT_BANKS,
    )
    parser.add_argument(
        "--performance-bank-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "swarm_selection" / "performance_bank.csv",
    )
    parser.add_argument("--front-count", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--back-count", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--back-capacity", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--deadline-ms", type=float, nargs="+", default=[35.0, 60.0, 90.0])
    parser.add_argument("--payload-budget-bytes", type=float, nargs="+", default=[4000.0, 6500.0, 10000.0])
    parser.add_argument("--action-id", nargs="+", default=["B3_TUNED", "B2_RECALL"])
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.5)
    parser.add_argument("--b2-min-delta-precision", type=float, default=-0.12)
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument("--close-regret-threshold", type=float, default=0.001)
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=ALGORITHMS,
        default=["independent_greedy", "capacity_aware_greedy", "global_matching"],
    )
    parser.add_argument("--max-exhaustive-front-count", type=int, default=5)
    parser.add_argument("--max-exhaustive-combinations", type=int, default=200000)
    parser.add_argument("--emit-optimizer-reports", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _front_id(index: int) -> str:
    return f"front_{index + 1:02d}"


def _back_id(index: int) -> str:
    return "back_shared_fast" if index == 0 else f"back_backup_{index:02d}"


def _build_scenario(*, front_count: int, back_count: int) -> FleetScenario:
    fronts = []
    for idx in range(front_count):
        base_x, base_y = FRONT_POSITIONS[idx % len(FRONT_POSITIONS)]
        ring = idx // len(FRONT_POSITIONS)
        fronts.append(
            UavSpec(
                uav_id=_front_id(idx),
                sender_device_id="orin_nx_10w" if idx < 2 else "orin_nx_15w",
                sender_load_profile="idle",
                sender_load_kind="none",
                position_m=(base_x + ring * 18.0, base_y + ring * 14.0),
                altitude_m=80.0,
                available_actions=(),
                occupancy_state=0,
                notes=f"Synthetic front UAV {idx + 1}.",
            )
        )
    backs = []
    for idx in range(back_count):
        base_x, base_y = BACK_POSITIONS[idx % len(BACK_POSITIONS)]
        ring = idx // len(BACK_POSITIONS)
        backs.append(
            UavSpec(
                uav_id=_back_id(idx),
                sender_device_id=BACK_DEVICE_IDS[idx % len(BACK_DEVICE_IDS)],
                sender_load_profile="idle",
                sender_load_kind="none",
                position_m=(base_x + ring * 90.0, base_y + ring * 55.0),
                altitude_m=80.0,
                available_actions=(),
                occupancy_state=0,
                notes=f"Synthetic back UAV {idx + 1}.",
            )
        )
    pairs = tuple(
        CollaborationPairSpec(
            front_uav_id=front.uav_id,
            back_uav_id=back.uav_id,
            actions=(),
        )
        for front in fronts
        for back in backs
    )
    return FleetScenario(
        scenario_id=f"stress_f{front_count}_b{back_count}",
        description="Synthetic multi-front assignment stress scenario.",
        edge=EdgeSpec(
            edge_id="stress_anchor",
            position_m=(0.0, 0.0),
            receiver_device_id="server_remote",
            receiver_load_profile="idle",
            receiver_load_kind="none",
        ),
        task=TaskSpec(
            task_id="stress_task",
            position_m=(0.0, 0.0),
            service_radius_m=600.0,
        ),
        link_model=LinkModelConfig(),
        uavs=tuple(fronts + backs),
        queue_residual_factor=0.5,
        collaboration=CollaborationSpec(enabled=True, allowed_pairs=pairs),
    )


def _front_requests(front_count: int) -> List[FrontRequest]:
    return [
        FrontRequest(
            front_uav_id=_front_id(idx),
            degradation_scenario=DEGRADATION_PATTERN[idx % len(DEGRADATION_PATTERN)],
        )
        for idx in range(front_count)
    ]


def _action_guards(args: argparse.Namespace) -> Dict[str, ActionGuard]:
    return {
        "B2_RECALL": ActionGuard(min_delta_precision=args.b2_min_delta_precision),
    }


def _build_candidates(
    *,
    scenario: FleetScenario,
    performance_bank: PerformanceBank,
    communication_records,
    requests: Sequence[FrontRequest],
    action_ids: Sequence[str],
    action_guards: Mapping[str, ActionGuard],
    args: argparse.Namespace,
) -> List[PairCommunicationCandidate]:
    candidates: List[PairCommunicationCandidate] = []
    for request in requests:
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
                    min_utility=args.min_utility,
                    action_guards=action_guards,
                    pair_mode="allowed_pairs",
                    front_uav_id=request.front_uav_id,
                )
            )
    return candidates


def _constraints(
    *,
    scenario: FleetScenario,
    back_capacity: int,
    deadline_ms: float,
    payload_budget_bytes: float,
) -> AssignmentConstraints:
    back_ids = [
        uav.uav_id
        for uav in scenario.uavs
        if uav.uav_id.startswith("back_")
    ]
    return AssignmentConstraints(
        default_back_capacity=back_capacity,
        back_capacities={back_id: back_capacity for back_id in back_ids},
        default_back_payload_budget_bytes=payload_budget_bytes,
        back_payload_budget_bytes={back_id: payload_budget_bytes for back_id in back_ids},
        deadline_ms=deadline_ms,
        min_realized_utility=0.0,
    )


def _run_algorithms(
    *,
    scenario_id: str,
    requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    algorithms: Sequence[str],
    min_utility: float,
    skip_exhaustive: bool,
) -> Dict[str, AssignmentResult]:
    results: Dict[str, AssignmentResult] = {}
    for algorithm in algorithms:
        if algorithm == "global_matching" and skip_exhaustive:
            continue
        started = time.perf_counter()
        if algorithm == "independent_greedy":
            result = independent_greedy_assignment(
                scenario_id=scenario_id,
                front_requests=requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        elif algorithm == "capacity_aware_greedy":
            result = capacity_aware_greedy_assignment(
                scenario_id=scenario_id,
                front_requests=requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        elif algorithm == "global_matching":
            result = global_matching_assignment(
                scenario_id=scenario_id,
                front_requests=requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        elif algorithm == "min_cost_flow":
            result = min_cost_flow_assignment(
                scenario_id=scenario_id,
                front_requests=requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm!r}")
        object.__setattr__(result, "_runtime_ms", (time.perf_counter() - started) * 1000.0)
        results[algorithm] = result
    return results


def _result_row(
    *,
    front_count: int,
    back_count: int,
    back_capacity: int,
    deadline_ms: float,
    payload_budget_bytes: float,
    result: AssignmentResult,
    reference_utility: float,
    candidate_count: int,
    exhaustive_ran: bool,
) -> Dict[str, str]:
    regret = reference_utility - result.total_realized_utility
    valid_utility = _valid_utility(result)
    valid_regret = reference_utility - valid_utility
    relative_regret = regret / reference_utility if reference_utility > 0.0 else 0.0
    valid_relative_regret = valid_regret / reference_utility if reference_utility > 0.0 else 0.0
    return {
        "front_count": str(front_count),
        "back_count": str(back_count),
        "back_capacity": str(back_capacity),
        "total_back_slots": str(back_count * back_capacity),
        "load_ratio": f"{front_count / max(back_count * back_capacity, 1):.6f}",
        "deadline_ms": f"{deadline_ms:.6f}",
        "payload_budget_bytes": f"{payload_budget_bytes:.6f}",
        "algorithm": result.algorithm,
        "candidate_count": str(candidate_count),
        "exhaustive_ran": "true" if exhaustive_ran else "false",
        "request_count": str(result.request_count),
        "selected_count": str(result.selected_count),
        "accepted_count": str(result.accepted_count),
        "capacity_violation_count": str(result.capacity_violation_count),
        "deadline_miss_count": str(result.deadline_miss_count),
        "link_budget_violation_count": str(result.link_budget_violation_count),
        "total_realized_utility": f"{result.total_realized_utility:.6f}",
        "total_valid_realized_utility": f"{valid_utility:.6f}",
        "mean_realized_latency_ms": f"{result.mean_realized_latency_ms:.6f}",
        "runtime_ms": f"{getattr(result, '_runtime_ms', 0.0):.6f}",
        "max_back_load": str(result.max_back_load),
        "regret_vs_reference": f"{regret:.6f}",
        "relative_regret_vs_reference": f"{relative_regret:.6f}",
        "valid_regret_vs_reference": f"{valid_regret:.6f}",
        "valid_relative_regret_vs_reference": f"{valid_relative_regret:.6f}",
    }


def _valid_utility(result: AssignmentResult) -> float:
    return sum(
        row.realized_utility
        for row in result.assignments
        if row.accepted and not row.violation and math.isfinite(row.realized_utility)
    )


def _estimate_exhaustive_combinations(
    *,
    requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    min_utility: float,
) -> int:
    total = 1
    for request in requests:
        candidate_count = sum(
            1
            for candidate in candidates
            if (
                candidate.front_uav_id == request.front_uav_id
                and candidate.degradation_scenario == request.degradation_scenario
                and candidate.feasible
                and math.isfinite(candidate.utility)
                and candidate.utility > min_utility
            )
        )
        total *= candidate_count + 1
    return total


def _comparison_row(
    *,
    front_count: int,
    back_count: int,
    back_capacity: int,
    deadline_ms: float,
    payload_budget_bytes: float,
    results: Mapping[str, AssignmentResult],
    close_regret_threshold: float,
    candidate_count: int,
    exhaustive_ran: bool,
) -> Dict[str, str]:
    reference = results.get("global_matching") or results.get("min_cost_flow")
    if reference is None:
        raise ValueError("comparison requires global_matching or min_cost_flow")
    independent = results.get("independent_greedy")
    capacity = results.get("capacity_aware_greedy")
    min_cost = results.get("min_cost_flow")

    def _gap(result: AssignmentResult | None) -> float:
        return reference.total_realized_utility - result.total_realized_utility if result else 0.0

    def _valid_gap(result: AssignmentResult | None) -> float:
        return reference.total_realized_utility - _valid_utility(result) if result else 0.0

    def _utility(result: AssignmentResult | None) -> str:
        return f"{result.total_realized_utility:.6f}" if result else ""

    def _valid_utility_text(result: AssignmentResult | None) -> str:
        return f"{_valid_utility(result):.6f}" if result else ""

    def _count(result: AssignmentResult | None, field: str) -> str:
        return str(getattr(result, field)) if result else ""

    def _close(result: AssignmentResult | None) -> str:
        if result is None:
            return ""
        return "true" if _gap(result) <= close_regret_threshold else "false"

    independent_failed = bool(
        independent
        and (
            independent.capacity_violation_count > 0
            or independent.deadline_miss_count > 0
            or independent.link_budget_violation_count > 0
        )
    )
    capacity_regret = _gap(capacity)
    capacity_valid_regret = _valid_gap(capacity)
    min_cost_gap = (
        results["global_matching"].total_realized_utility - min_cost.total_realized_utility
        if exhaustive_ran and min_cost and "global_matching" in results
        else 0.0
    )
    return {
        "front_count": str(front_count),
        "back_count": str(back_count),
        "back_capacity": str(back_capacity),
        "total_back_slots": str(back_count * back_capacity),
        "load_ratio": f"{front_count / max(back_count * back_capacity, 1):.6f}",
        "deadline_ms": f"{deadline_ms:.6f}",
        "payload_budget_bytes": f"{payload_budget_bytes:.6f}",
        "candidate_count": str(candidate_count),
        "exhaustive_ran": "true" if exhaustive_ran else "false",
        "reference_algorithm": reference.algorithm,
        "reference_utility": f"{reference.total_realized_utility:.6f}",
        "global_utility": _utility(results.get("global_matching")),
        "min_cost_flow_utility": _utility(min_cost),
        "min_cost_flow_gap_vs_global": f"{min_cost_gap:.6f}" if exhaustive_ran and min_cost else "",
        "min_cost_flow_exact_global": (
            "true" if exhaustive_ran and min_cost and abs(min_cost_gap) <= 1e-6 else ""
        ),
        "min_cost_flow_runtime_ms": f"{getattr(min_cost, '_runtime_ms', 0.0):.6f}" if min_cost else "",
        "independent_utility": _utility(independent),
        "independent_valid_utility": _valid_utility_text(independent),
        "independent_regret": f"{_gap(independent):.6f}" if independent else "",
        "independent_valid_regret": f"{_valid_gap(independent):.6f}" if independent else "",
        "independent_capacity_violations": _count(independent, "capacity_violation_count"),
        "independent_deadline_misses": _count(independent, "deadline_miss_count"),
        "independent_link_budget_violations": _count(independent, "link_budget_violation_count"),
        "independent_failed": "true" if independent_failed else "false",
        "capacity_utility": _utility(capacity),
        "capacity_valid_utility": _valid_utility_text(capacity),
        "capacity_regret": f"{capacity_regret:.6f}",
        "capacity_valid_regret": f"{capacity_valid_regret:.6f}",
        "capacity_relative_regret": (
            f"{capacity_regret / reference.total_realized_utility:.6f}"
            if capacity and reference.total_realized_utility > 0.0
            else "0.000000"
        ),
        "capacity_valid_relative_regret": (
            f"{capacity_valid_regret / reference.total_realized_utility:.6f}"
            if capacity and reference.total_realized_utility > 0.0
            else "0.000000"
        ),
        "capacity_close_to_reference": _close(capacity),
        "capacity_accepted_count": _count(capacity, "accepted_count"),
        "global_accepted_count": _count(results.get("global_matching"), "accepted_count"),
        "min_cost_flow_accepted_count": _count(min_cost, "accepted_count"),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _aggregate_rows(comparison_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in comparison_rows:
        grouped[(row["front_count"], row["back_count"], row["back_capacity"])].append(row)

    out: List[Dict[str, str]] = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(int(x) for x in item[0])):
        fail_rate = _mean(1.0 if row["independent_failed"] == "true" else 0.0 for row in rows)
        close_rate = _mean(1.0 if row["capacity_close_to_reference"] == "true" else 0.0 for row in rows)
        exact_rows = [row for row in rows if row.get("min_cost_flow_exact_global")]
        out.append(
            {
                "front_count": key[0],
                "back_count": key[1],
                "back_capacity": key[2],
                "case_count": str(len(rows)),
                "load_ratio": rows[0]["load_ratio"],
                "independent_failure_rate": f"{fail_rate:.6f}",
                "mean_independent_regret": f"{_mean(float(row['independent_regret']) for row in rows if row['independent_regret']):.6f}",
                "mean_independent_valid_regret": f"{_mean(float(row['independent_valid_regret']) for row in rows if row['independent_valid_regret']):.6f}",
                "mean_independent_capacity_violations": f"{_mean(float(row['independent_capacity_violations']) for row in rows if row['independent_capacity_violations']):.6f}",
                "mean_independent_deadline_misses": f"{_mean(float(row['independent_deadline_misses']) for row in rows if row['independent_deadline_misses']):.6f}",
                "capacity_close_rate": f"{close_rate:.6f}",
                "mean_capacity_regret": f"{_mean(float(row['capacity_regret']) for row in rows if row['capacity_regret']):.6f}",
                "mean_capacity_valid_regret": f"{_mean(float(row['capacity_valid_regret']) for row in rows if row['capacity_valid_regret']):.6f}",
                "mean_capacity_relative_regret": f"{_mean(float(row['capacity_relative_regret']) for row in rows if row['capacity_relative_regret']):.6f}",
                "min_cost_flow_exact_global_rate": (
                    f"{_mean(1.0 if row['min_cost_flow_exact_global'] == 'true' else 0.0 for row in exact_rows):.6f}"
                    if exact_rows
                    else ""
                ),
                "mean_min_cost_flow_runtime_ms": f"{_mean(float(row['min_cost_flow_runtime_ms']) for row in rows if row['min_cost_flow_runtime_ms']):.6f}",
            }
        )
    return out


def _load_ratio_rows(comparison_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Mapping[str, str]]] = defaultdict(list)
    for row in comparison_rows:
        grouped[row["load_ratio"]].append(row)
    out = []
    for load_ratio, rows in sorted(grouped.items(), key=lambda item: float(item[0])):
        out.append(
            {
                "load_ratio": load_ratio,
                "case_count": str(len(rows)),
                "independent_failure_rate": f"{_mean(1.0 if row['independent_failed'] == 'true' else 0.0 for row in rows):.6f}",
                "mean_independent_regret": f"{_mean(float(row['independent_regret']) for row in rows if row['independent_regret']):.6f}",
                "mean_independent_valid_regret": f"{_mean(float(row['independent_valid_regret']) for row in rows if row['independent_valid_regret']):.6f}",
                "capacity_close_rate": f"{_mean(1.0 if row['capacity_close_to_reference'] == 'true' else 0.0 for row in rows):.6f}",
                "mean_capacity_regret": f"{_mean(float(row['capacity_regret']) for row in rows if row['capacity_regret']):.6f}",
                "mean_capacity_valid_regret": f"{_mean(float(row['capacity_valid_regret']) for row in rows if row['capacity_valid_regret']):.6f}",
                "mean_min_cost_flow_runtime_ms": f"{_mean(float(row['min_cost_flow_runtime_ms']) for row in rows if row['min_cost_flow_runtime_ms']):.6f}",
            }
        )
    return out


def _optimizer_alignment_rows(comparison_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    return [
        dict(row)
        for row in comparison_rows
        if row.get("exhaustive_ran") == "true" and row.get("min_cost_flow_gap_vs_global") != ""
    ]


def _optimizer_scaling_rows(comparison_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in comparison_rows:
        grouped[(row["front_count"], row["back_count"], row["back_capacity"])].append(row)

    out: List[Dict[str, str]] = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(int(x) for x in item[0])):
        alignment_rows = [
            row for row in rows
            if row.get("min_cost_flow_exact_global") in {"true", "false"}
        ]
        runtime_values = [
            float(row["min_cost_flow_runtime_ms"])
            for row in rows
            if row.get("min_cost_flow_runtime_ms")
        ]
        accepted_values = [
            float(row["min_cost_flow_accepted_count"])
            for row in rows
            if row.get("min_cost_flow_accepted_count")
        ]
        out.append(
            {
                "front_count": key[0],
                "back_count": key[1],
                "back_capacity": key[2],
                "case_count": str(len(rows)),
                "max_candidate_count": str(max(int(row["candidate_count"]) for row in rows)),
                "mean_min_cost_flow_runtime_ms": f"{_mean(runtime_values):.6f}" if runtime_values else "",
                "max_min_cost_flow_runtime_ms": f"{max(runtime_values):.6f}" if runtime_values else "",
                "mean_min_cost_flow_accepted": f"{_mean(accepted_values):.6f}" if accepted_values else "",
                "min_cost_flow_exact_global_rate": (
                    f"{_mean(1.0 if row['min_cost_flow_exact_global'] == 'true' else 0.0 for row in alignment_rows):.6f}"
                    if alignment_rows
                    else ""
                ),
                "mean_min_cost_flow_gap_vs_global": (
                    f"{_mean(float(row['min_cost_flow_gap_vs_global']) for row in alignment_rows):.6f}"
                    if alignment_rows
                    else ""
                ),
            }
        )
    return out


def _optimizer_gap_rows(comparison_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in comparison_rows:
        if row.get("min_cost_flow_gap_vs_global") == "":
            continue
        if float(row["payload_budget_bytes"]) <= 4000.0:
            grouped[("payload_budget", "tight")].append(row)
        elif float(row["payload_budget_bytes"]) >= 10000.0:
            grouped[("payload_budget", "relaxed")].append(row)
        if float(row["deadline_ms"]) <= 35.0:
            grouped[("deadline", "tight")].append(row)
        elif float(row["deadline_ms"]) >= 90.0:
            grouped[("deadline", "relaxed")].append(row)
        load_ratio = float(row["load_ratio"])
        if load_ratio >= 1.0:
            grouped[("capacity_load", "tight")].append(row)
        else:
            grouped[("capacity_load", "relaxed")].append(row)

    out: List[Dict[str, str]] = []
    for key, rows in sorted(grouped.items()):
        out.append(
            {
                "constraint_axis": key[0],
                "bucket": key[1],
                "case_count": str(len(rows)),
                "exact_global_rate": f"{_mean(1.0 if row['min_cost_flow_exact_global'] == 'true' else 0.0 for row in rows):.6f}",
                "mean_gap_vs_global": f"{_mean(float(row['min_cost_flow_gap_vs_global']) for row in rows):.6f}",
                "max_gap_vs_global": f"{max(float(row['min_cost_flow_gap_vs_global']) for row in rows):.6f}",
            }
        )
    return out


def main() -> None:
    args = _parse_args()
    performance_bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    communication_records = []
    for path in args.communication_bank_csv:
        communication_records.extend(load_communication_cost_quality_bank(path.expanduser().resolve()))
    action_guards = _action_guards(args)

    result_rows: List[Dict[str, str]] = []
    comparison_rows: List[Dict[str, str]] = []
    total_cases = 0
    for front_count in args.front_count:
        for back_count in args.back_count:
            scenario = _build_scenario(front_count=front_count, back_count=back_count)
            requests = _front_requests(front_count)
            candidates = _build_candidates(
                scenario=scenario,
                performance_bank=performance_bank,
                communication_records=communication_records,
                requests=requests,
                action_ids=args.action_id,
                action_guards=action_guards,
                args=args,
            )
            exhaustive_combinations = _estimate_exhaustive_combinations(
                requests=requests,
                candidates=candidates,
                min_utility=args.min_utility,
            )
            for back_capacity in args.back_capacity:
                for deadline_ms in args.deadline_ms:
                    for payload_budget_bytes in args.payload_budget_bytes:
                        constraints = _constraints(
                            scenario=scenario,
                            back_capacity=back_capacity,
                            deadline_ms=deadline_ms,
                            payload_budget_bytes=payload_budget_bytes,
                        )
                        skip_exhaustive = (
                            front_count > args.max_exhaustive_front_count
                            or exhaustive_combinations > args.max_exhaustive_combinations
                        )
                        results = _run_algorithms(
                            scenario_id=scenario.scenario_id,
                            requests=requests,
                            candidates=candidates,
                            constraints=constraints,
                            algorithms=args.algorithm,
                            min_utility=args.min_utility,
                            skip_exhaustive=skip_exhaustive,
                        )
                        if not results:
                            continue
                        reference = results.get("global_matching") or results.get("min_cost_flow")
                        if reference is None:
                            raise ValueError("Run must include global_matching or min_cost_flow as reference")
                        reference_utility = reference.total_realized_utility
                        for result in results.values():
                            result_rows.append(
                                _result_row(
                                    front_count=front_count,
                                    back_count=back_count,
                                    back_capacity=back_capacity,
                                    deadline_ms=deadline_ms,
                                    payload_budget_bytes=payload_budget_bytes,
                                    result=result,
                                    reference_utility=reference_utility,
                                    candidate_count=len(candidates),
                                    exhaustive_ran="global_matching" in results,
                                )
                            )
                        comparison_rows.append(
                            _comparison_row(
                                front_count=front_count,
                                back_count=back_count,
                                back_capacity=back_capacity,
                                deadline_ms=deadline_ms,
                                payload_budget_bytes=payload_budget_bytes,
                                results=results,
                                close_regret_threshold=args.close_regret_threshold,
                                candidate_count=len(candidates),
                                exhaustive_ran="global_matching" in results,
                            )
                        )
                        total_cases += 1

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "stress_sweep_algorithm_summary.csv", result_rows)
    _write_csv(out_dir / "stress_sweep_comparison.csv", comparison_rows)
    _write_csv(out_dir / "stress_sweep_front_back_summary.csv", _aggregate_rows(comparison_rows))
    _write_csv(out_dir / "stress_sweep_load_ratio_summary.csv", _load_ratio_rows(comparison_rows))
    if args.emit_optimizer_reports:
        _write_csv(out_dir / "optimizer_algorithm_summary.csv", result_rows)
        _write_csv(out_dir / "optimizer_small_alignment.csv", _optimizer_alignment_rows(comparison_rows))
        _write_csv(out_dir / "optimizer_medium_scaling.csv", _optimizer_scaling_rows(comparison_rows))
        _write_csv(out_dir / "optimizer_gap_by_constraint.csv", _optimizer_gap_rows(comparison_rows))

    independent_fail_rate = _mean(
        1.0 if row["independent_failed"] == "true" else 0.0
        for row in comparison_rows
    )
    capacity_close_rate = _mean(
        1.0 if row["capacity_close_to_reference"] == "true" else 0.0
        for row in comparison_rows
    )
    alignment_rows = _optimizer_alignment_rows(comparison_rows)
    exact_mcf_rate = _mean(
        1.0 if row["min_cost_flow_exact_global"] == "true" else 0.0
        for row in alignment_rows
    )
    print("=" * 96)
    print(f"cases: {total_cases}")
    print(f"algorithm_rows: {len(result_rows)}")
    print(f"algorithms: {','.join(args.algorithm)}")
    print(f"independent_failure_rate: {independent_fail_rate:.6f}")
    print(f"capacity_close_rate: {capacity_close_rate:.6f}")
    if alignment_rows:
        print(f"min_cost_flow_exact_global_rate: {exact_mcf_rate:.6f}")
    print("-" * 96)
    print(f"comparison_csv: {out_dir / 'stress_sweep_comparison.csv'}")
    print(f"algorithm_summary_csv: {out_dir / 'stress_sweep_algorithm_summary.csv'}")
    print(f"front_back_summary_csv: {out_dir / 'stress_sweep_front_back_summary.csv'}")
    print(f"load_ratio_summary_csv: {out_dir / 'stress_sweep_load_ratio_summary.csv'}")
    if args.emit_optimizer_reports:
        print(f"optimizer_alignment_csv: {out_dir / 'optimizer_small_alignment.csv'}")
        print(f"optimizer_scaling_csv: {out_dir / 'optimizer_medium_scaling.csv'}")
        print(f"optimizer_gap_csv: {out_dir / 'optimizer_gap_by_constraint.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
