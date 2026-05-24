from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Sequence

from .communication_assignment import (
    AssignmentConstraints,
    FrontRequest,
    capacity_aware_greedy_assignment,
    min_cost_flow_assignment,
)
from .communication_selector import PairCommunicationCandidate


@dataclass(frozen=True)
class RollingRequest:
    request_id: str
    front_uav_id: str
    degradation_scenario: str
    arrival_step: int
    arrival_time_ms: float


@dataclass(frozen=True)
class RollingStepResult:
    algorithm: str
    run_id: str
    step: int
    time_ms: float
    new_request_count: int
    pending_before_count: int
    accepted_count: int
    expired_count: int
    pending_after_count: int
    total_realized_utility: float
    mean_response_latency_ms: float
    max_back_residual_ms: float
    mean_back_residual_ms: float


@dataclass(frozen=True)
class RollingRequestResult:
    algorithm: str
    run_id: str
    request_id: str
    front_uav_id: str
    degradation_scenario: str
    arrival_step: int
    arrival_time_ms: float
    completion_step: int
    completion_time_ms: float
    status: str
    back_uav_id: str
    action_id: str
    realized_utility: float
    response_latency_ms: float
    wait_before_service_ms: float
    fail_reason: str


@dataclass(frozen=True)
class RollingRunResult:
    algorithm: str
    run_id: str
    steps: int
    step_ms: float
    generated_count: int
    accepted_count: int
    expired_count: int
    pending_count: int
    total_realized_utility: float
    mean_response_latency_ms: float
    deadline_miss_rate: float
    mean_back_residual_ms: float
    max_back_residual_ms: float
    step_results: Sequence[RollingStepResult]
    request_results: Sequence[RollingRequestResult]


def service_ms(candidate: PairCommunicationCandidate) -> float:
    semantic_ms = candidate.semantic_extra_latency_ms if math.isfinite(candidate.semantic_extra_latency_ms) else 0.0
    tx_ms = candidate.front_to_back_tx_ms if math.isfinite(candidate.front_to_back_tx_ms) else 0.0
    return max(0.0, semantic_ms) + max(0.0, tx_ms)


def decay_back_residuals(
    residuals: Mapping[str, float],
    *,
    step_ms: float,
) -> Dict[str, float]:
    return {
        back_id: max(0.0, float(value) - float(step_ms))
        for back_id, value in residuals.items()
    }


def add_service_to_residuals(
    residuals: Mapping[str, float],
    assignments: Sequence,
) -> Dict[str, float]:
    out = dict(residuals)
    for assignment in assignments:
        if not assignment.accepted:
            continue
        out[assignment.back_uav_id] = out.get(assignment.back_uav_id, 0.0) + max(
            0.0,
            float(assignment.semantic_extra_latency_ms) + float(assignment.front_to_back_tx_ms),
        )
    return out


def generate_arrivals(
    *,
    step: int,
    time_ms: float,
    front_ids: Sequence[str],
    degradation_pattern: Sequence[str],
    arrival_prob: float,
    rng: random.Random,
) -> List[RollingRequest]:
    arrivals: List[RollingRequest] = []
    for index, front_id in enumerate(front_ids):
        if rng.random() > arrival_prob:
            continue
        degradation = degradation_pattern[(step + index) % len(degradation_pattern)]
        arrivals.append(
            RollingRequest(
                request_id=f"req_s{step:04d}_{front_id}",
                front_uav_id=front_id,
                degradation_scenario=degradation,
                arrival_step=step,
                arrival_time_ms=time_ms,
            )
        )
    return arrivals


def build_rolling_candidates(
    *,
    pending_requests: Sequence[RollingRequest],
    base_candidates_by_key: Mapping[tuple[str, str], Sequence[PairCommunicationCandidate]],
    back_residual_ms: Mapping[str, float],
    now_ms: float,
    reset_back_residual: bool,
) -> List[PairCommunicationCandidate]:
    candidates: List[PairCommunicationCandidate] = []
    for request in pending_requests:
        wait_ms = max(0.0, now_ms - request.arrival_time_ms)
        for base in base_candidates_by_key.get((request.front_uav_id, request.degradation_scenario), ()):
            residual_ms = 0.0 if reset_back_residual else float(back_residual_ms.get(base.back_uav_id, 0.0))
            pair_latency = base.pair_extra_latency_ms + wait_ms + residual_ms
            utility = (
                base.predicted_delta_quality
                - base.precision_penalty
                - base.lambda_latency * pair_latency
                - base.lambda_payload * base.extra_payload_bytes
                if base.feasible and math.isfinite(pair_latency)
                else float("nan")
            )
            candidates.append(
                replace(
                    base,
                    scenario_id=f"{base.scenario_id}_rolling",
                    front_uav_id=request.request_id,
                    pair_extra_latency_ms=pair_latency,
                    back_queue_delay_ms=base.back_queue_delay_ms + residual_ms,
                    utility=utility,
                    trigger_collaboration=base.feasible and math.isfinite(utility) and utility > 0.0,
                )
            )
    return candidates


def estimate_back_lookahead_pressure(
    *,
    step: int,
    front_ids: Sequence[str],
    degradation_pattern: Sequence[str],
    base_candidates_by_key: Mapping[tuple[str, str], Sequence[PairCommunicationCandidate]],
    lookahead_steps: int,
) -> Dict[str, float]:
    """Estimate future semantic opportunity pressure for each back UAV.

    The rolling simulator does not know future Bernoulli arrivals at decision
    time. This forecast is intentionally conservative and deterministic: it
    asks which backs would be valuable if each front produced one request in
    the next few pattern steps. The policy uses the score as a soft reservation
    penalty, so current low-value work is less likely to occupy a back that is
    predicted to be useful soon.
    """
    pressure: Dict[str, float] = {}
    if lookahead_steps <= 0:
        return pressure

    for horizon_offset in range(1, lookahead_steps + 1):
        forecast_step = step + horizon_offset
        discount = 1.0 / float(horizon_offset)
        for index, front_id in enumerate(front_ids):
            degradation = degradation_pattern[(forecast_step + index) % len(degradation_pattern)]
            best_by_back: Dict[str, float] = {}
            for candidate in base_candidates_by_key.get((front_id, degradation), ()):
                if not (
                    candidate.feasible
                    and math.isfinite(candidate.utility)
                    and candidate.utility > 0.0
                ):
                    continue
                current_best = best_by_back.get(candidate.back_uav_id, 0.0)
                best_by_back[candidate.back_uav_id] = max(current_best, candidate.utility)
            for back_id, utility in best_by_back.items():
                pressure[back_id] = pressure.get(back_id, 0.0) + discount * utility

    return pressure


def apply_lookahead_pressure(
    *,
    candidates: Sequence[PairCommunicationCandidate],
    back_pressure: Mapping[str, float],
    pressure_weight: float,
) -> List[PairCommunicationCandidate]:
    if pressure_weight <= 0.0 or not back_pressure:
        return list(candidates)

    adjusted: List[PairCommunicationCandidate] = []
    for candidate in candidates:
        pressure = max(0.0, float(back_pressure.get(candidate.back_uav_id, 0.0)))
        if pressure <= 0.0 or not math.isfinite(candidate.utility):
            adjusted.append(candidate)
            continue
        utility = candidate.utility - pressure_weight * pressure
        adjusted.append(
            replace(
                candidate,
                utility=utility,
                trigger_collaboration=candidate.feasible and math.isfinite(utility) and utility > 0.0,
            )
        )
    return adjusted


def run_rolling_assignment(
    *,
    algorithm: str,
    run_id: str,
    front_ids: Sequence[str],
    back_ids: Sequence[str],
    degradation_pattern: Sequence[str],
    base_candidates_by_key: Mapping[tuple[str, str], Sequence[PairCommunicationCandidate]],
    constraints: AssignmentConstraints,
    steps: int,
    step_ms: float,
    arrival_prob: float,
    seed: int,
    min_utility: float = 0.0,
    lookahead_steps: int = 0,
    lookahead_pressure_weight: float = 0.15,
) -> RollingRunResult:
    rng = random.Random(seed)
    pending: List[RollingRequest] = []
    request_results: List[RollingRequestResult] = []
    step_results: List[RollingStepResult] = []
    back_residual_ms: Dict[str, float] = {back_id: 0.0 for back_id in back_ids}
    generated_count = 0

    for step in range(steps):
        now_ms = step * step_ms
        back_residual_ms = decay_back_residuals(back_residual_ms, step_ms=step_ms)
        arrivals = generate_arrivals(
            step=step,
            time_ms=now_ms,
            front_ids=front_ids,
            degradation_pattern=degradation_pattern,
            arrival_prob=arrival_prob,
            rng=rng,
        )
        generated_count += len(arrivals)
        pending.extend(arrivals)

        expired_now: List[RollingRequest] = []
        active_pending: List[RollingRequest] = []
        for request in pending:
            if now_ms - request.arrival_time_ms > constraints.deadline_ms:
                expired_now.append(request)
            else:
                active_pending.append(request)
        pending = active_pending
        for request in expired_now:
            request_results.append(
                RollingRequestResult(
                    algorithm=algorithm,
                    run_id=run_id,
                    request_id=request.request_id,
                    front_uav_id=request.front_uav_id,
                    degradation_scenario=request.degradation_scenario,
                    arrival_step=request.arrival_step,
                    arrival_time_ms=request.arrival_time_ms,
                    completion_step=step,
                    completion_time_ms=now_ms,
                    status="expired",
                    back_uav_id="",
                    action_id="none",
                    realized_utility=0.0,
                    response_latency_ms=now_ms - request.arrival_time_ms,
                    wait_before_service_ms=now_ms - request.arrival_time_ms,
                    fail_reason="deadline_expired_before_assignment",
                )
            )

        candidates = build_rolling_candidates(
            pending_requests=pending,
            base_candidates_by_key=base_candidates_by_key,
            back_residual_ms=back_residual_ms,
            now_ms=now_ms,
            reset_back_residual=(algorithm == "reset_min_cost_flow"),
        )
        if algorithm == "rolling_lookahead_min_cost_flow":
            candidates = apply_lookahead_pressure(
                candidates=candidates,
                back_pressure=estimate_back_lookahead_pressure(
                    step=step,
                    front_ids=front_ids,
                    degradation_pattern=degradation_pattern,
                    base_candidates_by_key=base_candidates_by_key,
                    lookahead_steps=lookahead_steps,
                ),
                pressure_weight=lookahead_pressure_weight,
            )
        front_requests = [
            FrontRequest(
                front_uav_id=request.request_id,
                degradation_scenario=request.degradation_scenario,
            )
            for request in pending
        ]
        if algorithm in {
            "rolling_min_cost_flow",
            "rolling_lookahead_min_cost_flow",
            "reset_min_cost_flow",
        }:
            assignment = min_cost_flow_assignment(
                scenario_id=run_id,
                front_requests=front_requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        elif algorithm == "rolling_capacity_aware_greedy":
            assignment = capacity_aware_greedy_assignment(
                scenario_id=run_id,
                front_requests=front_requests,
                candidates=candidates,
                constraints=constraints,
                min_utility=min_utility,
            )
        else:
            raise ValueError(f"Unsupported rolling algorithm: {algorithm!r}")

        accepted_ids = {
            row.front_uav_id
            for row in assignment.assignments
            if row.accepted and not row.violation
        }
        request_by_id = {request.request_id: request for request in pending}
        for row in assignment.assignments:
            if not row.accepted or row.violation:
                continue
            request = request_by_id[row.front_uav_id]
            response_latency = row.realized_pair_extra_latency_ms
            request_results.append(
                RollingRequestResult(
                    algorithm=algorithm,
                    run_id=run_id,
                    request_id=request.request_id,
                    front_uav_id=request.front_uav_id,
                    degradation_scenario=request.degradation_scenario,
                    arrival_step=request.arrival_step,
                    arrival_time_ms=request.arrival_time_ms,
                    completion_step=step,
                    completion_time_ms=request.arrival_time_ms + response_latency,
                    status="accepted",
                    back_uav_id=row.back_uav_id,
                    action_id=row.action_id,
                    realized_utility=row.realized_utility,
                    response_latency_ms=response_latency,
                    wait_before_service_ms=now_ms - request.arrival_time_ms,
                    fail_reason="",
                )
            )

        pending = [request for request in pending if request.request_id not in accepted_ids]
        if algorithm != "reset_min_cost_flow":
            back_residual_ms = add_service_to_residuals(back_residual_ms, assignment.assignments)

        accepted_rows = [row for row in assignment.assignments if row.accepted and not row.violation]
        response_latencies = [row.realized_pair_extra_latency_ms for row in accepted_rows]
        residual_values = list(back_residual_ms.values()) or [0.0]
        step_results.append(
            RollingStepResult(
                algorithm=algorithm,
                run_id=run_id,
                step=step,
                time_ms=now_ms,
                new_request_count=len(arrivals),
                pending_before_count=len(pending) + len(accepted_ids),
                accepted_count=len(accepted_rows),
                expired_count=len(expired_now),
                pending_after_count=len(pending),
                total_realized_utility=sum(row.realized_utility for row in accepted_rows),
                mean_response_latency_ms=(
                    sum(response_latencies) / len(response_latencies)
                    if response_latencies
                    else 0.0
                ),
                max_back_residual_ms=max(residual_values),
                mean_back_residual_ms=sum(residual_values) / len(residual_values),
            )
        )

    final_time_ms = steps * step_ms
    for request in pending:
        request_results.append(
            RollingRequestResult(
                algorithm=algorithm,
                run_id=run_id,
                request_id=request.request_id,
                front_uav_id=request.front_uav_id,
                degradation_scenario=request.degradation_scenario,
                arrival_step=request.arrival_step,
                arrival_time_ms=request.arrival_time_ms,
                completion_step=steps,
                completion_time_ms=final_time_ms,
                status="pending",
                back_uav_id="",
                action_id="none",
                realized_utility=0.0,
                response_latency_ms=final_time_ms - request.arrival_time_ms,
                wait_before_service_ms=final_time_ms - request.arrival_time_ms,
                fail_reason="simulation_ended",
            )
        )

    accepted = [row for row in request_results if row.status == "accepted"]
    expired = [row for row in request_results if row.status == "expired"]
    pending_final = [row for row in request_results if row.status == "pending"]
    response_latencies = [row.response_latency_ms for row in accepted]
    residual_samples = [row.mean_back_residual_ms for row in step_results]
    max_residual_samples = [row.max_back_residual_ms for row in step_results]
    return RollingRunResult(
        algorithm=algorithm,
        run_id=run_id,
        steps=steps,
        step_ms=step_ms,
        generated_count=generated_count,
        accepted_count=len(accepted),
        expired_count=len(expired),
        pending_count=len(pending_final),
        total_realized_utility=sum(row.realized_utility for row in accepted),
        mean_response_latency_ms=(
            sum(response_latencies) / len(response_latencies)
            if response_latencies
            else 0.0
        ),
        deadline_miss_rate=(len(expired) + len(pending_final)) / float(generated_count) if generated_count else 0.0,
        mean_back_residual_ms=sum(residual_samples) / len(residual_samples) if residual_samples else 0.0,
        max_back_residual_ms=max(max_residual_samples) if max_residual_samples else 0.0,
        step_results=tuple(step_results),
        request_results=tuple(request_results),
    )


def rolling_summary_row(result: RollingRunResult) -> dict[str, str]:
    return {
        "algorithm": result.algorithm,
        "run_id": result.run_id,
        "steps": str(result.steps),
        "step_ms": f"{result.step_ms:.6f}",
        "generated_count": str(result.generated_count),
        "accepted_count": str(result.accepted_count),
        "expired_count": str(result.expired_count),
        "pending_count": str(result.pending_count),
        "total_realized_utility": f"{result.total_realized_utility:.6f}",
        "mean_response_latency_ms": f"{result.mean_response_latency_ms:.6f}",
        "deadline_miss_rate": f"{result.deadline_miss_rate:.6f}",
        "mean_back_residual_ms": f"{result.mean_back_residual_ms:.6f}",
        "max_back_residual_ms": f"{result.max_back_residual_ms:.6f}",
    }


def rolling_step_row(row: RollingStepResult) -> dict[str, str]:
    return {
        "algorithm": row.algorithm,
        "run_id": row.run_id,
        "step": str(row.step),
        "time_ms": f"{row.time_ms:.6f}",
        "new_request_count": str(row.new_request_count),
        "pending_before_count": str(row.pending_before_count),
        "accepted_count": str(row.accepted_count),
        "expired_count": str(row.expired_count),
        "pending_after_count": str(row.pending_after_count),
        "total_realized_utility": f"{row.total_realized_utility:.6f}",
        "mean_response_latency_ms": f"{row.mean_response_latency_ms:.6f}",
        "max_back_residual_ms": f"{row.max_back_residual_ms:.6f}",
        "mean_back_residual_ms": f"{row.mean_back_residual_ms:.6f}",
    }


def rolling_request_row(row: RollingRequestResult) -> dict[str, str]:
    return {
        "algorithm": row.algorithm,
        "run_id": row.run_id,
        "request_id": row.request_id,
        "front_uav_id": row.front_uav_id,
        "degradation_scenario": row.degradation_scenario,
        "arrival_step": str(row.arrival_step),
        "arrival_time_ms": f"{row.arrival_time_ms:.6f}",
        "completion_step": str(row.completion_step),
        "completion_time_ms": f"{row.completion_time_ms:.6f}",
        "status": row.status,
        "back_uav_id": row.back_uav_id,
        "action_id": row.action_id,
        "realized_utility": f"{row.realized_utility:.6f}",
        "response_latency_ms": f"{row.response_latency_ms:.6f}",
        "wait_before_service_ms": f"{row.wait_before_service_ms:.6f}",
        "fail_reason": row.fail_reason,
    }
