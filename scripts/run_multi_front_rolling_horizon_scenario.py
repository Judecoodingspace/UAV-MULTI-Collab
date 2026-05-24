#!/usr/bin/env python3
"""
Rolling-horizon multi-front / multi-back semantic assignment sweep.

This runner extends the static assignment experiments with time-varying request
arrivals and residual back-side queue delay. It compares an optimistic reset
optimizer against rolling policies that carry queue state across time steps.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import load_performance_bank  # noqa: E402
from swarm_selection.communication_assignment import AssignmentConstraints, FrontRequest  # noqa: E402
from swarm_selection.communication_selector import (  # noqa: E402
    ActionGuard,
    PairCommunicationCandidate,
    evaluate_pair_communication_candidates,
    load_communication_cost_quality_bank,
)
from swarm_selection.link_models import LinkModelConfig  # noqa: E402
from swarm_selection.performance_bank import PerformanceBank  # noqa: E402
from swarm_selection.rolling_assignment import (  # noqa: E402
    RollingRunResult,
    rolling_request_row,
    rolling_step_row,
    rolling_summary_row,
    run_rolling_assignment,
)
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
    / "exp_20260514_004_multi_front_rolling_horizon_scheduling"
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
    "reset_min_cost_flow",
    "rolling_capacity_aware_greedy",
    "rolling_min_cost_flow",
    "rolling_lookahead_min_cost_flow",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run rolling-horizon multi-UAV semantic assignment sweep."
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
    parser.add_argument("--front-count", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--back-count", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--back-capacity", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--arrival-prob", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--deadline-ms", type=float, nargs="+", default=[60.0, 120.0])
    parser.add_argument("--payload-budget-bytes", type=float, nargs="+", default=[6500.0, 10000.0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--step-ms", type=float, default=50.0)
    parser.add_argument("--seed", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--action-id", nargs="+", default=["B3_TUNED", "B2_RECALL"])
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.5)
    parser.add_argument("--b2-min-delta-precision", type=float, default=-0.12)
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument("--lookahead-steps", type=int, nargs="+", default=[3])
    parser.add_argument("--lookahead-pressure-weight", type=float, nargs="+", default=[0.15])
    parser.add_argument("--algorithm", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    parser.add_argument("--skip-step-detail", action="store_true")
    parser.add_argument("--skip-request-detail", action="store_true")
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
                notes=f"Synthetic rolling front UAV {idx + 1}.",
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
                notes=f"Synthetic rolling back UAV {idx + 1}.",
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
        scenario_id=f"rolling_f{front_count}_b{back_count}",
        description="Synthetic rolling multi-front assignment scenario.",
        edge=EdgeSpec(
            edge_id="rolling_anchor",
            position_m=(0.0, 0.0),
            receiver_device_id="server_remote",
            receiver_load_profile="idle",
            receiver_load_kind="none",
        ),
        task=TaskSpec(
            task_id="rolling_task",
            position_m=(0.0, 0.0),
            service_radius_m=600.0,
        ),
        link_model=LinkModelConfig(),
        uavs=tuple(fronts + backs),
        queue_residual_factor=0.5,
        collaboration=CollaborationSpec(enabled=True, allowed_pairs=pairs),
    )


def _constraints(
    *,
    scenario: FleetScenario,
    back_capacity: int,
    deadline_ms: float,
    payload_budget_bytes: float,
) -> AssignmentConstraints:
    back_ids = [uav.uav_id for uav in scenario.uavs if uav.uav_id.startswith("back_")]
    return AssignmentConstraints(
        default_back_capacity=back_capacity,
        back_capacities={back_id: back_capacity for back_id in back_ids},
        default_back_payload_budget_bytes=payload_budget_bytes,
        back_payload_budget_bytes={back_id: payload_budget_bytes for back_id in back_ids},
        deadline_ms=deadline_ms,
        min_realized_utility=0.0,
    )


def _action_guards(args: argparse.Namespace) -> Dict[str, ActionGuard]:
    return {
        "B2_RECALL": ActionGuard(min_delta_precision=args.b2_min_delta_precision),
    }


def _build_base_candidates_by_key(
    *,
    scenario: FleetScenario,
    performance_bank: PerformanceBank,
    communication_records,
    action_ids: Sequence[str],
    action_guards: Mapping[str, ActionGuard],
    args: argparse.Namespace,
) -> Dict[Tuple[str, str], List[PairCommunicationCandidate]]:
    out: Dict[Tuple[str, str], List[PairCommunicationCandidate]] = {}
    front_ids = [uav.uav_id for uav in scenario.uavs if uav.uav_id.startswith("front_")]
    for front_id in front_ids:
        for degradation in sorted(set(DEGRADATION_PATTERN)):
            candidates: List[PairCommunicationCandidate] = []
            for action_id in action_ids:
                candidates.extend(
                    evaluate_pair_communication_candidates(
                        scenario=scenario,
                        performance_bank=performance_bank,
                        communication_records=communication_records,
                        degradation_scenario=degradation,
                        action_id=action_id,
                        lambda_latency=args.lambda_latency,
                        lambda_payload=args.lambda_payload,
                        precision_penalty_weight=args.precision_penalty_weight,
                        min_utility=args.min_utility,
                        action_guards=action_guards,
                        pair_mode="allowed_pairs",
                        front_uav_id=front_id,
                    )
                )
            out[(front_id, degradation)] = candidates
    return out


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


def _augment_row(
    *,
    row: Mapping[str, str],
    front_count: int,
    back_count: int,
    back_capacity: int,
    arrival_prob: float,
    deadline_ms: float,
    payload_budget_bytes: float,
    seed: int,
    lookahead_steps: int,
    lookahead_pressure_weight: float,
) -> Dict[str, str]:
    total_slots = back_count * back_capacity
    prefix = {
        "front_count": str(front_count),
        "back_count": str(back_count),
        "back_capacity": str(back_capacity),
        "total_back_slots": str(total_slots),
        "arrival_prob": f"{arrival_prob:.6f}",
        "offered_load": f"{front_count * arrival_prob / max(total_slots, 1):.6f}",
        "deadline_ms": f"{deadline_ms:.6f}",
        "payload_budget_bytes": f"{payload_budget_bytes:.6f}",
        "seed": str(seed),
        "lookahead_steps": str(lookahead_steps),
        "lookahead_pressure_weight": f"{lookahead_pressure_weight:.6f}",
    }
    return {**prefix, **dict(row)}


def _queue_summary_rows(summary_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, str, str, str, str, str, str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in summary_rows:
        grouped[
            (
                row["front_count"],
                row["back_count"],
                row["back_capacity"],
                row["arrival_prob"],
                row["deadline_ms"],
                row["payload_budget_bytes"],
                row["lookahead_steps"],
                row["lookahead_pressure_weight"],
                row["algorithm"],
            )
        ].append(row)

    out: List[Dict[str, str]] = []
    for key, rows in sorted(grouped.items(), key=lambda item: (int(item[0][0]), int(item[0][1]), int(item[0][2]), float(item[0][3]), float(item[0][4]), float(item[0][5]), int(item[0][6]), float(item[0][7]), item[0][8])):
        out.append(
            {
                "front_count": key[0],
                "back_count": key[1],
                "back_capacity": key[2],
                "total_back_slots": rows[0]["total_back_slots"],
                "arrival_prob": key[3],
                "offered_load": rows[0]["offered_load"],
                "deadline_ms": key[4],
                "payload_budget_bytes": key[5],
                "lookahead_steps": key[6],
                "lookahead_pressure_weight": key[7],
                "algorithm": key[8],
                "seed_count": str(len(rows)),
                "mean_generated": f"{_mean(float(row['generated_count']) for row in rows):.6f}",
                "mean_accepted": f"{_mean(float(row['accepted_count']) for row in rows):.6f}",
                "mean_expired": f"{_mean(float(row['expired_count']) for row in rows):.6f}",
                "mean_pending": f"{_mean(float(row['pending_count']) for row in rows):.6f}",
                "mean_total_realized_utility": f"{_mean(float(row['total_realized_utility']) for row in rows):.6f}",
                "mean_response_latency_ms": f"{_mean(float(row['mean_response_latency_ms']) for row in rows):.6f}",
                "mean_deadline_miss_rate": f"{_mean(float(row['deadline_miss_rate']) for row in rows):.6f}",
                "mean_back_residual_ms": f"{_mean(float(row['mean_back_residual_ms']) for row in rows):.6f}",
                "max_back_residual_ms": f"{max(float(row['max_back_residual_ms']) for row in rows):.6f}",
            }
        )
    return out


def _comparison_rows(summary_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, str, str, str, str, str, str, str], Dict[str, Mapping[str, str]]] = defaultdict(dict)
    for row in summary_rows:
        grouped[
            (
                row["front_count"],
                row["back_count"],
                row["back_capacity"],
                row["arrival_prob"],
                row["deadline_ms"],
                row["payload_budget_bytes"],
                row["seed"],
                row["lookahead_steps"],
                row["lookahead_pressure_weight"],
            )
        ][row["algorithm"]] = row

    out: List[Dict[str, str]] = []
    for key, by_algorithm in sorted(grouped.items(), key=lambda item: (int(item[0][0]), int(item[0][1]), int(item[0][2]), float(item[0][3]), float(item[0][4]), float(item[0][5]), int(item[0][6]), int(item[0][7]), float(item[0][8]))):
        rolling = by_algorithm.get("rolling_min_cost_flow")
        lookahead = by_algorithm.get("rolling_lookahead_min_cost_flow")
        greedy = by_algorithm.get("rolling_capacity_aware_greedy")
        reset = by_algorithm.get("reset_min_cost_flow")
        if rolling is None:
            continue

        def _metric(row: Mapping[str, str] | None, field: str) -> float:
            return float(row[field]) if row and row.get(field) else 0.0

        out.append(
            {
                "front_count": key[0],
                "back_count": key[1],
                "back_capacity": key[2],
                "total_back_slots": rolling["total_back_slots"],
                "arrival_prob": key[3],
                "offered_load": rolling["offered_load"],
                "deadline_ms": key[4],
                "payload_budget_bytes": key[5],
                "seed": key[6],
                "lookahead_steps": key[7],
                "lookahead_pressure_weight": key[8],
                "rolling_min_cost_flow_utility": rolling["total_realized_utility"],
                "rolling_min_cost_flow_deadline_miss_rate": rolling["deadline_miss_rate"],
                "rolling_min_cost_flow_mean_latency_ms": rolling["mean_response_latency_ms"],
                "rolling_min_cost_flow_max_residual_ms": rolling["max_back_residual_ms"],
                "lookahead_utility": lookahead["total_realized_utility"] if lookahead else "",
                "lookahead_deadline_miss_rate": lookahead["deadline_miss_rate"] if lookahead else "",
                "lookahead_mean_latency_ms": lookahead["mean_response_latency_ms"] if lookahead else "",
                "lookahead_max_residual_ms": lookahead["max_back_residual_ms"] if lookahead else "",
                "lookahead_gain_vs_rolling_mcf": f"{_metric(lookahead, 'total_realized_utility') - _metric(rolling, 'total_realized_utility'):.6f}" if lookahead else "",
                "lookahead_deadline_miss_gap": f"{_metric(lookahead, 'deadline_miss_rate') - _metric(rolling, 'deadline_miss_rate'):.6f}" if lookahead else "",
                "reset_utility": reset["total_realized_utility"] if reset else "",
                "reset_deadline_miss_rate": reset["deadline_miss_rate"] if reset else "",
                "reset_optimism_gap": f"{_metric(reset, 'total_realized_utility') - _metric(rolling, 'total_realized_utility'):.6f}" if reset else "",
                "reset_deadline_miss_gap": f"{_metric(rolling, 'deadline_miss_rate') - _metric(reset, 'deadline_miss_rate'):.6f}" if reset else "",
                "greedy_utility": greedy["total_realized_utility"] if greedy else "",
                "greedy_deadline_miss_rate": greedy["deadline_miss_rate"] if greedy else "",
                "greedy_regret_vs_rolling_mcf": f"{_metric(rolling, 'total_realized_utility') - _metric(greedy, 'total_realized_utility'):.6f}" if greedy else "",
                "greedy_deadline_miss_gap": f"{_metric(greedy, 'deadline_miss_rate') - _metric(rolling, 'deadline_miss_rate'):.6f}" if greedy else "",
            }
        )
    return out


def _load_by_summary_rows(summary_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in summary_rows:
        grouped[
            (
                row["offered_load"],
                row["lookahead_steps"],
                row["lookahead_pressure_weight"],
                row["algorithm"],
            )
        ].append(row)
    out: List[Dict[str, str]] = []
    for key, rows in sorted(grouped.items(), key=lambda item: (float(item[0][0]), int(item[0][1]), float(item[0][2]), item[0][3])):
        out.append(
            {
                "offered_load": key[0],
                "lookahead_steps": key[1],
                "lookahead_pressure_weight": key[2],
                "algorithm": key[3],
                "case_count": str(len(rows)),
                "mean_generated": f"{_mean(float(row['generated_count']) for row in rows):.6f}",
                "mean_accepted": f"{_mean(float(row['accepted_count']) for row in rows):.6f}",
                "mean_deadline_miss_rate": f"{_mean(float(row['deadline_miss_rate']) for row in rows):.6f}",
                "mean_response_latency_ms": f"{_mean(float(row['mean_response_latency_ms']) for row in rows):.6f}",
                "mean_back_residual_ms": f"{_mean(float(row['mean_back_residual_ms']) for row in rows):.6f}",
                "mean_total_realized_utility": f"{_mean(float(row['total_realized_utility']) for row in rows):.6f}",
            }
        )
    return out


def _write_config(args: argparse.Namespace, out_dir: Path) -> None:
    config = {
        "experiment_id": "exp_20260514_004_multi_front_rolling_horizon_scheduling",
        "communication_bank_csv": [str(path) for path in args.communication_bank_csv],
        "performance_bank_csv": str(args.performance_bank_csv),
        "front_count": args.front_count,
        "back_count": args.back_count,
        "back_capacity": args.back_capacity,
        "arrival_prob": args.arrival_prob,
        "deadline_ms": args.deadline_ms,
        "payload_budget_bytes": args.payload_budget_bytes,
        "steps": args.steps,
        "step_ms": args.step_ms,
        "seed": args.seed,
        "action_id": args.action_id,
        "lambda_latency": args.lambda_latency,
        "lambda_payload": args.lambda_payload,
        "precision_penalty_weight": args.precision_penalty_weight,
        "b2_min_delta_precision": args.b2_min_delta_precision,
        "min_utility": args.min_utility,
        "lookahead_steps": args.lookahead_steps,
        "lookahead_pressure_weight": args.lookahead_pressure_weight,
        "algorithm": args.algorithm,
        "skip_step_detail": args.skip_step_detail,
        "skip_request_detail": args.skip_request_detail,
    }
    (out_dir / "rolling_run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = _parse_args()
    performance_bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    communication_records = []
    for path in args.communication_bank_csv:
        communication_records.extend(load_communication_cost_quality_bank(path.expanduser().resolve()))
    action_guards = _action_guards(args)

    summary_rows: List[Dict[str, str]] = []
    step_rows: List[Dict[str, str]] = []
    request_rows: List[Dict[str, str]] = []
    total_cases = 0

    for front_count in args.front_count:
        for back_count in args.back_count:
            scenario = _build_scenario(front_count=front_count, back_count=back_count)
            front_ids = [_front_id(idx) for idx in range(front_count)]
            back_ids = [_back_id(idx) for idx in range(back_count)]
            base_candidates_by_key = _build_base_candidates_by_key(
                scenario=scenario,
                performance_bank=performance_bank,
                communication_records=communication_records,
                action_ids=args.action_id,
                action_guards=action_guards,
                args=args,
            )
            for back_capacity in args.back_capacity:
                for arrival_prob in args.arrival_prob:
                    for deadline_ms in args.deadline_ms:
                        for payload_budget_bytes in args.payload_budget_bytes:
                            constraints = _constraints(
                                scenario=scenario,
                                back_capacity=back_capacity,
                                deadline_ms=deadline_ms,
                                payload_budget_bytes=payload_budget_bytes,
                            )
                            for seed in args.seed:
                                run_id_base = (
                                    f"rolling_f{front_count}_b{back_count}"
                                    f"_c{back_capacity}_p{arrival_prob:.2f}"
                                    f"_d{deadline_ms:.0f}_pb{payload_budget_bytes:.0f}"
                                    f"_s{seed}"
                                )
                                for lookahead_steps in args.lookahead_steps:
                                    for lookahead_pressure_weight in args.lookahead_pressure_weight:
                                        for algorithm in args.algorithm:
                                            result: RollingRunResult = run_rolling_assignment(
                                                algorithm=algorithm,
                                                run_id=(
                                                    f"{run_id_base}"
                                                    f"_lh{lookahead_steps}"
                                                    f"_lw{lookahead_pressure_weight:.3f}"
                                                    f"_{algorithm}"
                                                ),
                                                front_ids=front_ids,
                                                back_ids=back_ids,
                                                degradation_pattern=DEGRADATION_PATTERN,
                                                base_candidates_by_key=base_candidates_by_key,
                                                constraints=constraints,
                                                steps=args.steps,
                                                step_ms=args.step_ms,
                                                arrival_prob=arrival_prob,
                                                seed=seed,
                                                min_utility=args.min_utility,
                                                lookahead_steps=lookahead_steps,
                                                lookahead_pressure_weight=lookahead_pressure_weight,
                                            )
                                            summary_rows.append(
                                                _augment_row(
                                                    row=rolling_summary_row(result),
                                                    front_count=front_count,
                                                    back_count=back_count,
                                                    back_capacity=back_capacity,
                                                    arrival_prob=arrival_prob,
                                                    deadline_ms=deadline_ms,
                                                    payload_budget_bytes=payload_budget_bytes,
                                                    seed=seed,
                                                    lookahead_steps=lookahead_steps,
                                                    lookahead_pressure_weight=lookahead_pressure_weight,
                                                )
                                            )
                                            if not args.skip_step_detail:
                                                for step_row in result.step_results:
                                                    step_rows.append(
                                                        _augment_row(
                                                            row=rolling_step_row(step_row),
                                                            front_count=front_count,
                                                            back_count=back_count,
                                                            back_capacity=back_capacity,
                                                            arrival_prob=arrival_prob,
                                                            deadline_ms=deadline_ms,
                                                            payload_budget_bytes=payload_budget_bytes,
                                                            seed=seed,
                                                            lookahead_steps=lookahead_steps,
                                                            lookahead_pressure_weight=lookahead_pressure_weight,
                                                        )
                                                    )
                                            if not args.skip_request_detail:
                                                for request_row in result.request_results:
                                                    request_rows.append(
                                                        _augment_row(
                                                            row=rolling_request_row(request_row),
                                                            front_count=front_count,
                                                            back_count=back_count,
                                                            back_capacity=back_capacity,
                                                            arrival_prob=arrival_prob,
                                                            deadline_ms=deadline_ms,
                                                            payload_budget_bytes=payload_budget_bytes,
                                                            seed=seed,
                                                            lookahead_steps=lookahead_steps,
                                                            lookahead_pressure_weight=lookahead_pressure_weight,
                                                        )
                                                    )
                                        total_cases += 1

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "rolling_algorithm_summary.csv", summary_rows)
    _write_csv(out_dir / "rolling_step_detail.csv", step_rows)
    _write_csv(out_dir / "rolling_request_detail.csv", request_rows)
    queue_rows = _queue_summary_rows(summary_rows)
    comparison_rows = _comparison_rows(summary_rows)
    _write_csv(out_dir / "rolling_queue_summary.csv", queue_rows)
    _write_csv(out_dir / "rolling_comparison_summary.csv", comparison_rows)
    _write_csv(out_dir / "rolling_load_summary.csv", _load_by_summary_rows(summary_rows))
    _write_config(args, out_dir)

    print("=" * 96)
    print(f"cases: {total_cases}")
    print(f"algorithm_rows: {len(summary_rows)}")
    print(f"step_rows: {len(step_rows)}")
    print(f"request_rows: {len(request_rows)}")
    print(f"algorithms: {','.join(args.algorithm)}")
    print("-" * 96)
    for algorithm in args.algorithm:
        rows = [row for row in summary_rows if row["algorithm"] == algorithm]
        print(
            f"{algorithm:<30} "
            f"mean_accepted={_mean(float(row['accepted_count']) for row in rows):.3f} "
            f"mean_deadline_miss_rate={_mean(float(row['deadline_miss_rate']) for row in rows):.6f} "
            f"mean_latency_ms={_mean(float(row['mean_response_latency_ms']) for row in rows):.3f} "
            f"mean_utility={_mean(float(row['total_realized_utility']) for row in rows):.6f}"
        )
    print("-" * 96)
    print(f"algorithm_summary_csv: {out_dir / 'rolling_algorithm_summary.csv'}")
    print(f"queue_summary_csv: {out_dir / 'rolling_queue_summary.csv'}")
    print(f"comparison_summary_csv: {out_dir / 'rolling_comparison_summary.csv'}")
    print(f"load_summary_csv: {out_dir / 'rolling_load_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
