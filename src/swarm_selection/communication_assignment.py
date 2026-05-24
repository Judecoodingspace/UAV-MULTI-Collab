from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

from .communication_selector import PairCommunicationCandidate


@dataclass(frozen=True)
class FrontRequest:
    front_uav_id: str
    degradation_scenario: str


@dataclass(frozen=True)
class AssignmentConstraints:
    default_back_capacity: int = 1
    back_capacities: Mapping[str, int] | None = None
    default_back_payload_budget_bytes: float = math.inf
    back_payload_budget_bytes: Mapping[str, float] | None = None
    deadline_ms: float = math.inf
    min_realized_utility: float = 0.0


@dataclass(frozen=True)
class RealizedAssignment:
    algorithm: str
    scenario_id: str
    front_uav_id: str
    degradation_scenario: str
    back_uav_id: str
    action_id: str
    action_name: str
    raw_utility: float
    realized_utility: float
    predicted_delta_quality: float
    precision_penalty: float
    raw_pair_extra_latency_ms: float
    contention_wait_ms: float
    realized_pair_extra_latency_ms: float
    semantic_extra_latency_ms: float
    front_to_back_tx_ms: float
    extra_payload_bytes: float
    back_capacity: int
    back_load_before: int
    back_payload_before_bytes: float
    accepted: bool
    violation: bool
    fail_reason: str
    selection_rank: int


@dataclass(frozen=True)
class AssignmentResult:
    algorithm: str
    scenario_id: str
    request_count: int
    selected_count: int
    accepted_count: int
    dropped_count: int
    capacity_violation_count: int
    deadline_miss_count: int
    link_budget_violation_count: int
    total_raw_utility: float
    total_realized_utility: float
    mean_realized_latency_ms: float
    max_back_load: int
    assignments: Sequence[RealizedAssignment]


@dataclass
class _FlowEdge:
    to: int
    rev: int
    capacity: int
    cost: int
    candidate: PairCommunicationCandidate | None = None
    slot_index: int = 0


@dataclass(frozen=True)
class _FlowSelection:
    candidate: PairCommunicationCandidate
    request_index: int
    slot_index: int


def _finite(value: float) -> bool:
    return math.isfinite(value)


def _candidate_sort_key(candidate: PairCommunicationCandidate) -> tuple:
    return (
        candidate.front_uav_id,
        candidate.degradation_scenario,
        candidate.back_uav_id,
        candidate.action_id,
        f"{candidate.utility:.12f}" if _finite(candidate.utility) else "",
        f"{candidate.pair_extra_latency_ms:.12f}" if _finite(candidate.pair_extra_latency_ms) else "",
    )


def _back_capacity(back_uav_id: str, constraints: AssignmentConstraints) -> int:
    if constraints.back_capacities and back_uav_id in constraints.back_capacities:
        return int(constraints.back_capacities[back_uav_id])
    return int(constraints.default_back_capacity)


def _back_payload_budget(back_uav_id: str, constraints: AssignmentConstraints) -> float:
    if constraints.back_payload_budget_bytes and back_uav_id in constraints.back_payload_budget_bytes:
        return float(constraints.back_payload_budget_bytes[back_uav_id])
    return float(constraints.default_back_payload_budget_bytes)


def _service_ms(candidate: PairCommunicationCandidate) -> float:
    semantic_ms = candidate.semantic_extra_latency_ms if _finite(candidate.semantic_extra_latency_ms) else 0.0
    tx_ms = candidate.front_to_back_tx_ms if _finite(candidate.front_to_back_tx_ms) else 0.0
    return max(0.0, semantic_ms) + max(0.0, tx_ms)


def _realized_utility(
    candidate: PairCommunicationCandidate,
    *,
    realized_latency_ms: float,
) -> float:
    return (
        candidate.predicted_delta_quality
        - candidate.precision_penalty
        - candidate.lambda_latency * realized_latency_ms
        - candidate.lambda_payload * candidate.extra_payload_bytes
    )


def candidates_by_front(
    candidates: Sequence[PairCommunicationCandidate],
    *,
    min_utility: float = 0.0,
) -> Dict[str, List[PairCommunicationCandidate]]:
    grouped: Dict[str, List[PairCommunicationCandidate]] = defaultdict(list)
    for candidate in candidates:
        if (
            candidate.feasible
            and _finite(candidate.utility)
            and candidate.utility > min_utility
        ):
            grouped[candidate.front_uav_id].append(candidate)
    for front_id, items in grouped.items():
        grouped[front_id] = sorted(
            items,
            key=lambda item: (
                item.utility,
                -item.pair_extra_latency_ms,
                item.action_id,
                item.back_uav_id,
            ),
            reverse=True,
        )
    return dict(grouped)


def realize_assignments(
    *,
    algorithm: str,
    scenario_id: str,
    request_count: int,
    selected: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    enforce_constraints: bool,
) -> AssignmentResult:
    back_load: Dict[str, int] = defaultdict(int)
    back_payload: Dict[str, float] = defaultdict(float)
    back_service_ms: Dict[str, float] = defaultdict(float)
    rows: List[RealizedAssignment] = []
    capacity_violations = 0
    deadline_misses = 0
    link_budget_violations = 0
    accepted_count = 0

    for rank, candidate in enumerate(selected, start=1):
        back_id = candidate.back_uav_id
        capacity = _back_capacity(back_id, constraints)
        payload_budget = _back_payload_budget(back_id, constraints)
        load_before = back_load[back_id]
        payload_before = back_payload[back_id]
        contention_wait_ms = back_service_ms[back_id]
        realized_latency_ms = candidate.pair_extra_latency_ms + contention_wait_ms
        realized_utility = _realized_utility(
            candidate,
            realized_latency_ms=realized_latency_ms,
        )

        fail_reasons: List[str] = []
        if load_before >= capacity:
            fail_reasons.append("back_capacity_exceeded")
        if payload_before + candidate.extra_payload_bytes > payload_budget:
            fail_reasons.append("back_payload_budget_exceeded")
        if _finite(constraints.deadline_ms) and realized_latency_ms > constraints.deadline_ms:
            fail_reasons.append("deadline_missed")
        if realized_utility <= constraints.min_realized_utility:
            fail_reasons.append("non_positive_realized_utility")

        violates = bool(fail_reasons)
        if "back_capacity_exceeded" in fail_reasons:
            capacity_violations += 1
        if "back_payload_budget_exceeded" in fail_reasons:
            link_budget_violations += 1
        if "deadline_missed" in fail_reasons:
            deadline_misses += 1

        accepted = not (enforce_constraints and violates)
        if accepted:
            back_load[back_id] += 1
            back_payload[back_id] += candidate.extra_payload_bytes
            back_service_ms[back_id] += _service_ms(candidate)
            accepted_count += 1

        rows.append(
            RealizedAssignment(
                algorithm=algorithm,
                scenario_id=scenario_id,
                front_uav_id=candidate.front_uav_id,
                degradation_scenario=candidate.degradation_scenario,
                back_uav_id=back_id,
                action_id=candidate.action_id,
                action_name=candidate.action_name,
                raw_utility=candidate.utility,
                realized_utility=realized_utility,
                predicted_delta_quality=candidate.predicted_delta_quality,
                precision_penalty=candidate.precision_penalty,
                raw_pair_extra_latency_ms=candidate.pair_extra_latency_ms,
                contention_wait_ms=contention_wait_ms,
                realized_pair_extra_latency_ms=realized_latency_ms,
                semantic_extra_latency_ms=candidate.semantic_extra_latency_ms,
                front_to_back_tx_ms=candidate.front_to_back_tx_ms,
                extra_payload_bytes=candidate.extra_payload_bytes,
                back_capacity=capacity,
                back_load_before=load_before,
                back_payload_before_bytes=payload_before,
                accepted=accepted,
                violation=violates,
                fail_reason=",".join(fail_reasons),
                selection_rank=rank,
            )
        )

    accepted_rows = [row for row in rows if row.accepted]
    realized_latencies = [
        row.realized_pair_extra_latency_ms
        for row in accepted_rows
        if _finite(row.realized_pair_extra_latency_ms)
    ]
    total_raw = sum(row.raw_utility for row in rows if _finite(row.raw_utility))
    total_realized = sum(
        row.realized_utility
        for row in accepted_rows
        if _finite(row.realized_utility)
    )
    mean_latency = (
        sum(realized_latencies) / len(realized_latencies)
        if realized_latencies
        else 0.0
    )

    return AssignmentResult(
        algorithm=algorithm,
        scenario_id=scenario_id,
        request_count=request_count,
        selected_count=len(selected),
        accepted_count=accepted_count,
        dropped_count=len(rows) - accepted_count,
        capacity_violation_count=capacity_violations,
        deadline_miss_count=deadline_misses,
        link_budget_violation_count=link_budget_violations,
        total_raw_utility=total_raw,
        total_realized_utility=total_realized,
        mean_realized_latency_ms=mean_latency,
        max_back_load=max(back_load.values()) if back_load else 0,
        assignments=tuple(rows),
    )


def independent_greedy_assignment(
    *,
    scenario_id: str,
    front_requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    min_utility: float = 0.0,
) -> AssignmentResult:
    grouped = candidates_by_front(candidates, min_utility=min_utility)
    selected: List[PairCommunicationCandidate] = []
    for request in front_requests:
        request_candidates = [
            item
            for item in grouped.get(request.front_uav_id, [])
            if item.degradation_scenario == request.degradation_scenario
        ]
        if request_candidates:
            selected.append(request_candidates[0])
    return realize_assignments(
        algorithm="independent_greedy",
        scenario_id=scenario_id,
        request_count=len(front_requests),
        selected=selected,
        constraints=constraints,
        enforce_constraints=False,
    )


def capacity_aware_greedy_assignment(
    *,
    scenario_id: str,
    front_requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    min_utility: float = 0.0,
) -> AssignmentResult:
    request_keys = {
        (request.front_uav_id, request.degradation_scenario)
        for request in front_requests
    }
    ranked = sorted(
        (
            candidate
            for candidate in candidates
            if (
                (candidate.front_uav_id, candidate.degradation_scenario) in request_keys
                and candidate.feasible
                and _finite(candidate.utility)
                and candidate.utility > min_utility
            )
        ),
        key=lambda item: (
            item.utility,
            item.utility / max(item.extra_payload_bytes, 1.0),
            -item.pair_extra_latency_ms,
            item.front_uav_id,
            item.action_id,
            item.back_uav_id,
        ),
        reverse=True,
    )

    selected: List[PairCommunicationCandidate] = []
    assigned_fronts: set[str] = set()
    for candidate in ranked:
        if candidate.front_uav_id in assigned_fronts:
            continue
        trial = realize_assignments(
            algorithm="capacity_aware_greedy",
            scenario_id=scenario_id,
            request_count=len(front_requests),
            selected=selected + [candidate],
            constraints=constraints,
            enforce_constraints=True,
        )
        if trial.assignments and trial.assignments[-1].accepted:
            selected.append(candidate)
            assigned_fronts.add(candidate.front_uav_id)

    return realize_assignments(
        algorithm="capacity_aware_greedy",
        scenario_id=scenario_id,
        request_count=len(front_requests),
        selected=selected,
        constraints=constraints,
        enforce_constraints=True,
    )


def global_matching_assignment(
    *,
    scenario_id: str,
    front_requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    min_utility: float = 0.0,
) -> AssignmentResult:
    grouped = candidates_by_front(candidates, min_utility=min_utility)
    choices: List[List[PairCommunicationCandidate | None]] = []
    for request in front_requests:
        request_candidates = [
            item
            for item in grouped.get(request.front_uav_id, [])
            if item.degradation_scenario == request.degradation_scenario
        ]
        choices.append([None] + request_candidates)

    best_result = realize_assignments(
        algorithm="global_matching",
        scenario_id=scenario_id,
        request_count=len(front_requests),
        selected=[],
        constraints=constraints,
        enforce_constraints=True,
    )
    best_key = (
        best_result.total_realized_utility,
        best_result.accepted_count,
        -best_result.mean_realized_latency_ms,
    )
    for combo in itertools.product(*choices):
        selected = [item for item in combo if item is not None]
        result = realize_assignments(
            algorithm="global_matching",
            scenario_id=scenario_id,
            request_count=len(front_requests),
            selected=selected,
            constraints=constraints,
            enforce_constraints=True,
        )
        key = (
            result.total_realized_utility,
            result.accepted_count,
            -result.mean_realized_latency_ms,
        )
        if key > best_key:
            best_result = result
            best_key = key
    return best_result


def _add_flow_edge(
    graph: List[List[_FlowEdge]],
    src: int,
    dst: int,
    capacity: int,
    cost: int,
    candidate: PairCommunicationCandidate | None = None,
    slot_index: int = 0,
) -> None:
    graph[src].append(
        _FlowEdge(
            to=dst,
            rev=len(graph[dst]),
            capacity=capacity,
            cost=cost,
            candidate=candidate,
            slot_index=slot_index,
        )
    )
    graph[dst].append(
        _FlowEdge(
            to=src,
            rev=len(graph[src]) - 1,
            capacity=0,
            cost=-cost,
            candidate=None,
        )
    )


def _min_cost_positive_flow(
    graph: List[List[_FlowEdge]],
    source: int,
    sink: int,
) -> None:
    node_count = len(graph)

    while True:
        dist = [math.inf] * node_count
        prev_node = [-1] * node_count
        prev_edge = [-1] * node_count
        dist[source] = 0

        for _ in range(node_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                if not math.isfinite(dist[node]):
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge.capacity <= 0:
                        continue
                    next_dist = dist[node] + edge.cost
                    if next_dist < dist[edge.to]:
                        dist[edge.to] = next_dist
                        prev_node[edge.to] = node
                        prev_edge[edge.to] = edge_index
                        changed = True
            if not changed:
                break

        if not math.isfinite(dist[sink]) or dist[sink] >= 0:
            break

        node = sink
        while node != source:
            parent = prev_node[node]
            edge_index = prev_edge[node]
            edge = graph[parent][edge_index]
            edge.capacity -= 1
            graph[node][edge.rev].capacity += 1
            node = parent


def _selected_from_flow(
    graph: Sequence[Sequence[_FlowEdge]],
    request_nodes: Sequence[int],
    request_index_by_front: Mapping[str, int],
) -> List[PairCommunicationCandidate]:
    selections: List[_FlowSelection] = []
    for request_node in request_nodes:
        for edge in graph[request_node]:
            if edge.candidate is None:
                continue
            reverse_edge = graph[edge.to][edge.rev]
            if reverse_edge.capacity <= 0:
                continue
            candidate = edge.candidate
            selections.append(
                _FlowSelection(
                    candidate=candidate,
                    request_index=request_index_by_front[candidate.front_uav_id],
                    slot_index=edge.slot_index,
                )
            )
    return [
        item.candidate
        for item in sorted(
            selections,
            key=lambda item: (
                item.slot_index,
                item.request_index,
                item.candidate.back_uav_id,
                item.candidate.action_id,
            ),
        )
    ]


def min_cost_flow_assignment(
    *,
    scenario_id: str,
    front_requests: Sequence[FrontRequest],
    candidates: Sequence[PairCommunicationCandidate],
    constraints: AssignmentConstraints,
    min_utility: float = 0.0,
) -> AssignmentResult:
    """Capacity-scalable assignment optimizer over static candidate utilities.

    This v1 min-cost-flow model optimizes front uniqueness and back capacity.
    Payload budget, queue contention, and realized deadline effects are still
    checked by ``realize_assignments`` after candidate selection.
    """
    request_keys = {
        (request.front_uav_id, request.degradation_scenario)
        for request in front_requests
    }
    request_index_by_front = {
        request.front_uav_id: index
        for index, request in enumerate(front_requests)
    }
    request_node_by_key = {
        (request.front_uav_id, request.degradation_scenario): index + 1
        for index, request in enumerate(front_requests)
    }
    filtered = [
        candidate
        for candidate in candidates
        if (
            (candidate.front_uav_id, candidate.degradation_scenario) in request_keys
            and candidate.feasible
            and _finite(candidate.utility)
            and candidate.utility > min_utility
        )
    ]
    best_by_tuple: Dict[tuple[str, str, str, str], PairCommunicationCandidate] = {}
    for candidate in sorted(filtered, key=_candidate_sort_key):
        key = (
            candidate.front_uav_id,
            candidate.degradation_scenario,
            candidate.back_uav_id,
            candidate.action_id,
        )
        previous = best_by_tuple.get(key)
        if previous is None or (
            candidate.utility,
            -candidate.pair_extra_latency_ms,
            candidate.action_id,
            candidate.back_uav_id,
        ) > (
            previous.utility,
            -previous.pair_extra_latency_ms,
            previous.action_id,
            previous.back_uav_id,
        ):
            best_by_tuple[key] = candidate

    source = 0
    request_nodes = [
        request_node_by_key[(request.front_uav_id, request.degradation_scenario)]
        for request in front_requests
    ]
    back_ids = sorted({candidate.back_uav_id for candidate in best_by_tuple.values()})
    slot_nodes: List[tuple[str, int, int]] = []
    next_node = 1 + len(front_requests)
    for back_id in back_ids:
        for slot_index in range(max(0, _back_capacity(back_id, constraints))):
            slot_nodes.append((back_id, slot_index, next_node))
            next_node += 1
    sink = next_node
    graph: List[List[_FlowEdge]] = [[] for _ in range(sink + 1)]

    for request in front_requests:
        request_node = request_node_by_key[(request.front_uav_id, request.degradation_scenario)]
        _add_flow_edge(graph, source, request_node, 1, 0)
    for _back_id, _slot_index, slot_node in slot_nodes:
        _add_flow_edge(graph, slot_node, sink, 1, 0)

    cost_scale = 1_000_000
    for candidate in sorted(best_by_tuple.values(), key=_candidate_sort_key):
        request_node = request_node_by_key[(candidate.front_uav_id, candidate.degradation_scenario)]
        payload_budget = _back_payload_budget(candidate.back_uav_id, constraints)
        for back_id, slot_index, slot_node in slot_nodes:
            if back_id != candidate.back_uav_id:
                continue
            if _finite(payload_budget) and candidate.extra_payload_bytes * (slot_index + 1) > payload_budget:
                continue
            realized_latency_ms = candidate.pair_extra_latency_ms + slot_index * _service_ms(candidate)
            if _finite(constraints.deadline_ms) and realized_latency_ms > constraints.deadline_ms:
                continue
            realized_utility = _realized_utility(
                candidate,
                realized_latency_ms=realized_latency_ms,
            )
            if realized_utility <= constraints.min_realized_utility:
                continue
            cost = -int(round(realized_utility * cost_scale))
            if cost >= 0:
                continue
            _add_flow_edge(
                graph,
                request_node,
                slot_node,
                1,
                cost,
                candidate=candidate,
                slot_index=slot_index,
            )

    _min_cost_positive_flow(graph, source, sink)
    selected = _selected_from_flow(
        graph,
        request_nodes,
        request_index_by_front,
    )
    return realize_assignments(
        algorithm="min_cost_flow",
        scenario_id=scenario_id,
        request_count=len(front_requests),
        selected=selected,
        constraints=constraints,
        enforce_constraints=True,
    )


def assignment_result_to_summary_row(result: AssignmentResult) -> dict[str, str]:
    regret = ""
    return {
        "algorithm": result.algorithm,
        "scenario_id": result.scenario_id,
        "request_count": str(result.request_count),
        "selected_count": str(result.selected_count),
        "accepted_count": str(result.accepted_count),
        "dropped_count": str(result.dropped_count),
        "capacity_violation_count": str(result.capacity_violation_count),
        "deadline_miss_count": str(result.deadline_miss_count),
        "link_budget_violation_count": str(result.link_budget_violation_count),
        "total_raw_utility": f"{result.total_raw_utility:.6f}",
        "total_realized_utility": f"{result.total_realized_utility:.6f}",
        "mean_realized_latency_ms": f"{result.mean_realized_latency_ms:.6f}",
        "max_back_load": str(result.max_back_load),
        "regret_vs_global": regret,
    }


def realized_assignment_to_row(row: RealizedAssignment) -> dict[str, str]:
    return {
        "algorithm": row.algorithm,
        "scenario_id": row.scenario_id,
        "selection_rank": str(row.selection_rank),
        "front_uav_id": row.front_uav_id,
        "degradation_scenario": row.degradation_scenario,
        "back_uav_id": row.back_uav_id,
        "action_id": row.action_id,
        "action_name": row.action_name,
        "accepted": "true" if row.accepted else "false",
        "violation": "true" if row.violation else "false",
        "fail_reason": row.fail_reason,
        "raw_utility": f"{row.raw_utility:.6f}",
        "realized_utility": f"{row.realized_utility:.6f}",
        "predicted_delta_quality": f"{row.predicted_delta_quality:.6f}",
        "precision_penalty": f"{row.precision_penalty:.6f}",
        "raw_pair_extra_latency_ms": f"{row.raw_pair_extra_latency_ms:.6f}",
        "contention_wait_ms": f"{row.contention_wait_ms:.6f}",
        "realized_pair_extra_latency_ms": f"{row.realized_pair_extra_latency_ms:.6f}",
        "semantic_extra_latency_ms": f"{row.semantic_extra_latency_ms:.6f}",
        "front_to_back_tx_ms": f"{row.front_to_back_tx_ms:.6f}",
        "extra_payload_bytes": f"{row.extra_payload_bytes:.6f}",
        "back_capacity": str(row.back_capacity),
        "back_load_before": str(row.back_load_before),
        "back_payload_before_bytes": f"{row.back_payload_before_bytes:.6f}",
    }
