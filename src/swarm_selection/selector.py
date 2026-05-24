from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

from phase2_execution.config import get_action_spec

from .link_models import LinkEstimate, estimate_a2a_link, estimate_uav_to_edge_link
from .performance_bank import PerformanceBank, PerformanceRecord
from .scenario import FleetScenario, distance_m
from .system_costs import (
    DEFAULT_SPLIT_FEATURE_PAYLOAD_BYTES,
    QueueDelayEstimate,
    estimate_payload_tx_ms,
    estimate_queue_delay,
)


@dataclass(frozen=True)
class CandidateEvaluation:
    uav_id: str
    sender_device_id: str
    sender_load_profile: str
    sender_load_kind: str
    action_id: str
    action_name: str
    link_type: str
    network_profile: str
    task_distance_m: float
    uav_to_edge_distance_m: float
    uav_to_edge_slant_distance_m: float
    elevation_angle_deg: float
    los_probability: float
    estimated_path_loss_db: float
    estimated_rate_mbps: float
    estimated_rtt_ms: float
    occupancy_state: int
    occupancy_name: str
    occupancy_service_action_id: str
    occupied_service_ms: float
    queue_residual_factor: float
    queue_delay_ms: float
    task_penalty_ms: float
    execution_latency_ms: float
    base_e2e_mean_ms: float
    system_latency_ms: float
    gt_f1: float
    gt_ap50: float
    completed_ok_rate: float
    strict_pass_rate: float
    sender_front_ms: float
    uplink_ms: float
    receiver_ms: float
    return_ms: float
    feasible: bool
    fail_reason: str
    front_energy_j: float = float("nan")
    back_energy_j: float = float("nan")
    total_energy_j: float = float("nan")
    front_compute_occupancy_ms: float = float("nan")
    energy_scope: str = "unavailable"
    execution_mode: str = "single_uav"
    front_uav_id: str = ""
    back_uav_id: str = "none"
    front_sender_device_id: str = ""
    back_sender_device_id: str = "none"
    front_queue_delay_ms: float = 0.0
    back_queue_delay_ms: float = 0.0
    back_occupancy_state: int = 0
    back_occupancy_name: str = "none"
    back_occupied_service_ms: float = 0.0
    front_to_back_link_type: str = ""
    front_to_back_network_profile: str = ""
    front_to_back_distance_m: float = float("nan")
    front_to_back_rate_mbps: float = float("nan")
    front_to_back_tx_ms: float = float("nan")


@dataclass(frozen=True)
class SelectionResult:
    scenario_id: str
    candidates: Sequence[CandidateEvaluation]
    winners: Dict[str, CandidateEvaluation | None]


def _append_fail_reason(current: str, reason: str) -> str:
    if not current:
        return reason
    if reason in current.split(","):
        return current
    return f"{current},{reason}"


def _sum_finite(*values: float) -> float:
    total = 0.0
    found = False
    for value in values:
        if math.isfinite(value):
            total += value
            found = True
    return total if found else float("nan")


def _record_total_energy_j(record: PerformanceRecord) -> float:
    if math.isfinite(record.total_energy_j):
        if (
            math.isfinite(record.sender_energy_j)
            or (math.isfinite(record.receiver_energy_j) and record.receiver_energy_j > 0.0)
            or record.total_energy_j > 0.0
        ):
            return record.total_energy_j
    total = _sum_finite(
        record.sender_energy_j if math.isfinite(record.sender_energy_j) else float("nan"),
        record.receiver_energy_j
        if math.isfinite(record.receiver_energy_j) and record.receiver_energy_j > 0.0
        else float("nan"),
    )
    return total


def _record_front_occupancy_ms(action_id: str, record: PerformanceRecord) -> float:
    action = get_action_spec(action_id)
    if action.requires_remote:
        return record.sender_front_ms
    return record.e2e_mean_ms


def _record_to_candidate(
    *,
    scenario: FleetScenario,
    uav,
    action_id: str,
    link_estimate,
    queue_estimate: QueueDelayEstimate,
    record: PerformanceRecord | None,
) -> CandidateEvaluation:
    action = get_action_spec(action_id)
    task_distance = distance_m(uav.position_m, scenario.task.position_m)
    task_penalty_ms = task_distance * scenario.task.locality_penalty_ms_per_meter

    feasible = task_distance <= scenario.task.service_radius_m
    fail_reason = ""
    if not feasible:
        fail_reason = "task_out_of_range"
    if not queue_estimate.feasible:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, queue_estimate.fail_reason)

    if record is None:
        return CandidateEvaluation(
            uav_id=uav.uav_id,
            sender_device_id=uav.sender_device_id,
            sender_load_profile=uav.sender_load_profile,
            sender_load_kind=uav.sender_load_kind,
            action_id=action.action_id,
            action_name=action.action_name,
            link_type=link_estimate.link_type,
            network_profile=link_estimate.network_profile,
            task_distance_m=task_distance,
            uav_to_edge_distance_m=link_estimate.horizontal_distance_m,
            uav_to_edge_slant_distance_m=link_estimate.slant_distance_m,
            elevation_angle_deg=link_estimate.elevation_angle_deg,
            los_probability=link_estimate.los_probability,
            estimated_path_loss_db=link_estimate.expected_path_loss_db,
            estimated_rate_mbps=link_estimate.estimated_rate_mbps,
            estimated_rtt_ms=link_estimate.estimated_rtt_ms,
            occupancy_state=queue_estimate.occupancy_state,
            occupancy_name=queue_estimate.occupancy_name,
            occupancy_service_action_id=queue_estimate.occupancy_service_action_id,
            occupied_service_ms=queue_estimate.occupied_service_ms,
            queue_residual_factor=queue_estimate.queue_residual_factor,
            queue_delay_ms=queue_estimate.queue_delay_ms,
            task_penalty_ms=task_penalty_ms,
            execution_latency_ms=float("nan"),
            base_e2e_mean_ms=float("nan"),
            system_latency_ms=float("nan"),
            gt_f1=float("nan"),
            gt_ap50=float("nan"),
            completed_ok_rate=float("nan"),
            strict_pass_rate=float("nan"),
            sender_front_ms=float("nan"),
            uplink_ms=float("nan"),
            receiver_ms=float("nan"),
            return_ms=float("nan"),
            feasible=False,
            fail_reason=_append_fail_reason(fail_reason, "missing_performance_record"),
            front_energy_j=float("nan"),
            back_energy_j=float("nan"),
            total_energy_j=float("nan"),
            front_compute_occupancy_ms=float("nan"),
            energy_scope="missing_performance_record",
            execution_mode="single_uav",
            front_uav_id=uav.uav_id,
            back_uav_id="none",
            front_sender_device_id=uav.sender_device_id,
            back_sender_device_id="none",
            front_queue_delay_ms=queue_estimate.queue_delay_ms,
            back_queue_delay_ms=0.0,
        )

    if record.completed_ok_rate < 1.0 - 1e-9:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, "incomplete_runs")

    execution_latency_ms = record.e2e_mean_ms
    if not queue_estimate.feasible:
        system_latency_ms = float("nan")
    else:
        system_latency_ms = queue_estimate.queue_delay_ms + execution_latency_ms + task_penalty_ms
    back_energy_j = record.receiver_energy_j if math.isfinite(record.receiver_energy_j) else 0.0
    if action.requires_remote and not math.isfinite(record.receiver_energy_j):
        back_energy_j = float("nan")
    total_energy_j = _record_total_energy_j(record)
    if math.isfinite(record.sender_energy_j) and math.isfinite(record.receiver_energy_j) and record.receiver_energy_j > 0.0:
        energy_scope = "measured_sender_receiver"
    elif math.isfinite(record.sender_energy_j):
        energy_scope = "measured_sender_only"
    else:
        energy_scope = "unavailable"

    return CandidateEvaluation(
        uav_id=uav.uav_id,
        sender_device_id=uav.sender_device_id,
        sender_load_profile=uav.sender_load_profile,
        sender_load_kind=uav.sender_load_kind,
        action_id=record.action_id,
        action_name=record.action_name,
        link_type=link_estimate.link_type,
        network_profile=link_estimate.network_profile,
        task_distance_m=task_distance,
        uav_to_edge_distance_m=link_estimate.horizontal_distance_m,
        uav_to_edge_slant_distance_m=link_estimate.slant_distance_m,
        elevation_angle_deg=link_estimate.elevation_angle_deg,
        los_probability=link_estimate.los_probability,
        estimated_path_loss_db=link_estimate.expected_path_loss_db,
        estimated_rate_mbps=link_estimate.estimated_rate_mbps,
        estimated_rtt_ms=link_estimate.estimated_rtt_ms,
        occupancy_state=queue_estimate.occupancy_state,
        occupancy_name=queue_estimate.occupancy_name,
        occupancy_service_action_id=queue_estimate.occupancy_service_action_id,
        occupied_service_ms=queue_estimate.occupied_service_ms,
        queue_residual_factor=queue_estimate.queue_residual_factor,
        queue_delay_ms=queue_estimate.queue_delay_ms,
        task_penalty_ms=task_penalty_ms,
        execution_latency_ms=execution_latency_ms,
        base_e2e_mean_ms=record.e2e_mean_ms,
        system_latency_ms=system_latency_ms,
        gt_f1=record.gt_f1,
        gt_ap50=record.gt_ap50,
        completed_ok_rate=record.completed_ok_rate,
        strict_pass_rate=record.strict_pass_rate,
        sender_front_ms=record.sender_front_ms,
        uplink_ms=record.tx_mean_ms_uplink,
        receiver_ms=record.decode_mean_ms_receiver + record.infer_mean_ms_receiver + record.post_mean_ms_receiver,
        return_ms=record.return_mean_ms_downlink,
        feasible=feasible,
        fail_reason=fail_reason,
        front_energy_j=record.sender_energy_j,
        back_energy_j=back_energy_j,
        total_energy_j=total_energy_j,
        front_compute_occupancy_ms=_record_front_occupancy_ms(record.action_id, record),
        energy_scope=energy_scope,
        execution_mode="single_uav",
        front_uav_id=uav.uav_id,
        back_uav_id="none",
        front_sender_device_id=uav.sender_device_id,
        back_sender_device_id="none",
        front_queue_delay_ms=queue_estimate.queue_delay_ms,
        back_queue_delay_ms=0.0,
    )


def _record_to_collaboration_candidate(
    *,
    scenario: FleetScenario,
    front_uav,
    back_uav,
    action_id: str,
    front_link_estimate: LinkEstimate,
    front_to_back_link_estimate: LinkEstimate,
    front_to_back_network_profile: str,
    front_queue_estimate: QueueDelayEstimate,
    back_queue_estimate: QueueDelayEstimate,
    front_record: PerformanceRecord | None,
    back_record: PerformanceRecord | None,
    feature_payload_bytes: float,
    return_latency_ms: float,
) -> CandidateEvaluation:
    action = get_action_spec(action_id)
    task_distance = distance_m(front_uav.position_m, scenario.task.position_m)
    task_penalty_ms = task_distance * scenario.task.locality_penalty_ms_per_meter

    feasible = task_distance <= scenario.task.service_radius_m
    fail_reason = ""
    if not feasible:
        fail_reason = "task_out_of_range"
    if not front_queue_estimate.feasible:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, f"front_{front_queue_estimate.fail_reason}")
    if not back_queue_estimate.feasible:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, f"back_{back_queue_estimate.fail_reason}")
    if front_record is None:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, "missing_collab_front_record")
    if back_record is None:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, "missing_collab_back_record")

    if front_record is None or back_record is None:
        return CandidateEvaluation(
            uav_id=front_uav.uav_id,
            sender_device_id=front_uav.sender_device_id,
            sender_load_profile=front_uav.sender_load_profile,
            sender_load_kind=front_uav.sender_load_kind,
            action_id=action.action_id,
            action_name=f"{action.action_name}_collab",
            link_type=front_link_estimate.link_type,
            network_profile=front_link_estimate.network_profile,
            task_distance_m=task_distance,
            uav_to_edge_distance_m=front_link_estimate.horizontal_distance_m,
            uav_to_edge_slant_distance_m=front_link_estimate.slant_distance_m,
            elevation_angle_deg=front_link_estimate.elevation_angle_deg,
            los_probability=front_link_estimate.los_probability,
            estimated_path_loss_db=front_link_estimate.expected_path_loss_db,
            estimated_rate_mbps=front_link_estimate.estimated_rate_mbps,
            estimated_rtt_ms=front_link_estimate.estimated_rtt_ms,
            occupancy_state=front_queue_estimate.occupancy_state,
            occupancy_name=front_queue_estimate.occupancy_name,
            occupancy_service_action_id=front_queue_estimate.occupancy_service_action_id,
            occupied_service_ms=front_queue_estimate.occupied_service_ms,
            queue_residual_factor=front_queue_estimate.queue_residual_factor,
            queue_delay_ms=float("nan"),
            task_penalty_ms=task_penalty_ms,
            execution_latency_ms=float("nan"),
            base_e2e_mean_ms=float("nan"),
            system_latency_ms=float("nan"),
            gt_f1=float("nan"),
            gt_ap50=float("nan"),
            completed_ok_rate=float("nan"),
            strict_pass_rate=float("nan"),
            sender_front_ms=float("nan"),
            uplink_ms=float("nan"),
            receiver_ms=float("nan"),
            return_ms=float("nan"),
            feasible=False,
            fail_reason=fail_reason,
            front_energy_j=float("nan"),
            back_energy_j=float("nan"),
            total_energy_j=float("nan"),
            front_compute_occupancy_ms=float("nan"),
            energy_scope="missing_collaboration_record",
            execution_mode="split_collab",
            front_uav_id=front_uav.uav_id,
            back_uav_id=back_uav.uav_id,
            front_sender_device_id=front_uav.sender_device_id,
            back_sender_device_id=back_uav.sender_device_id,
            front_queue_delay_ms=front_queue_estimate.queue_delay_ms,
            back_queue_delay_ms=back_queue_estimate.queue_delay_ms,
            back_occupancy_state=back_queue_estimate.occupancy_state,
            back_occupancy_name=back_queue_estimate.occupancy_name,
            back_occupied_service_ms=back_queue_estimate.occupied_service_ms,
            front_to_back_link_type=front_to_back_link_estimate.link_type,
            front_to_back_network_profile=front_to_back_network_profile,
            front_to_back_distance_m=front_to_back_link_estimate.horizontal_distance_m,
            front_to_back_rate_mbps=front_to_back_link_estimate.estimated_rate_mbps,
            front_to_back_tx_ms=float("nan"),
        )

    if front_record.completed_ok_rate < 1.0 - 1e-9:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, "front_incomplete_runs")
    if back_record.completed_ok_rate < 1.0 - 1e-9:
        feasible = False
        fail_reason = _append_fail_reason(fail_reason, "back_incomplete_runs")

    front_to_back_tx_ms = estimate_payload_tx_ms(feature_payload_bytes, front_to_back_link_estimate)
    receiver_ms = (
        back_record.decode_mean_ms_receiver
        + back_record.infer_mean_ms_receiver
        + back_record.post_mean_ms_receiver
    )
    execution_latency_ms = (
        front_record.sender_front_ms
        + front_to_back_tx_ms
        + receiver_ms
        + return_latency_ms
    )
    queue_delay_ms = front_queue_estimate.queue_delay_ms + back_queue_estimate.queue_delay_ms
    system_latency_ms = (
        float("nan")
        if not front_queue_estimate.feasible or not back_queue_estimate.feasible
        else queue_delay_ms + execution_latency_ms + task_penalty_ms
    )
    front_energy_j = front_record.sender_energy_j
    back_energy_j = back_record.receiver_energy_j
    total_energy_j = _sum_finite(front_energy_j, back_energy_j)
    if math.isfinite(front_energy_j) and math.isfinite(back_energy_j):
        energy_scope = "measured_front_sender_and_back_receiver"
    elif math.isfinite(front_energy_j):
        energy_scope = "measured_front_sender_only"
    else:
        energy_scope = "unavailable"

    return CandidateEvaluation(
        uav_id=front_uav.uav_id,
        sender_device_id=front_uav.sender_device_id,
        sender_load_profile=front_uav.sender_load_profile,
        sender_load_kind=front_uav.sender_load_kind,
        action_id=front_record.action_id,
        action_name=f"{front_record.action_name}_collab",
        link_type=front_link_estimate.link_type,
        network_profile=front_link_estimate.network_profile,
        task_distance_m=task_distance,
        uav_to_edge_distance_m=front_link_estimate.horizontal_distance_m,
        uav_to_edge_slant_distance_m=front_link_estimate.slant_distance_m,
        elevation_angle_deg=front_link_estimate.elevation_angle_deg,
        los_probability=front_link_estimate.los_probability,
        estimated_path_loss_db=front_link_estimate.expected_path_loss_db,
        estimated_rate_mbps=front_link_estimate.estimated_rate_mbps,
        estimated_rtt_ms=front_link_estimate.estimated_rtt_ms,
        occupancy_state=front_queue_estimate.occupancy_state,
        occupancy_name=front_queue_estimate.occupancy_name,
        occupancy_service_action_id=front_queue_estimate.occupancy_service_action_id,
        occupied_service_ms=front_queue_estimate.occupied_service_ms,
        queue_residual_factor=front_queue_estimate.queue_residual_factor,
        queue_delay_ms=queue_delay_ms,
        task_penalty_ms=task_penalty_ms,
        execution_latency_ms=execution_latency_ms,
        base_e2e_mean_ms=execution_latency_ms,
        system_latency_ms=system_latency_ms,
        gt_f1=front_record.gt_f1,
        gt_ap50=front_record.gt_ap50,
        completed_ok_rate=min(front_record.completed_ok_rate, back_record.completed_ok_rate),
        strict_pass_rate=min(front_record.strict_pass_rate, back_record.strict_pass_rate),
        sender_front_ms=front_record.sender_front_ms,
        uplink_ms=front_to_back_tx_ms,
        receiver_ms=receiver_ms,
        return_ms=return_latency_ms,
        feasible=feasible,
        fail_reason=fail_reason,
        front_energy_j=front_energy_j,
        back_energy_j=back_energy_j,
        total_energy_j=total_energy_j,
        front_compute_occupancy_ms=front_record.sender_front_ms,
        energy_scope=energy_scope,
        execution_mode="split_collab",
        front_uav_id=front_uav.uav_id,
        back_uav_id=back_uav.uav_id,
        front_sender_device_id=front_uav.sender_device_id,
        back_sender_device_id=back_uav.sender_device_id,
        front_queue_delay_ms=front_queue_estimate.queue_delay_ms,
        back_queue_delay_ms=back_queue_estimate.queue_delay_ms,
        back_occupancy_state=back_queue_estimate.occupancy_state,
        back_occupancy_name=back_queue_estimate.occupancy_name,
        back_occupied_service_ms=back_queue_estimate.occupied_service_ms,
        front_to_back_link_type=front_to_back_link_estimate.link_type,
        front_to_back_network_profile=front_to_back_network_profile,
        front_to_back_distance_m=front_to_back_link_estimate.horizontal_distance_m,
        front_to_back_rate_mbps=front_to_back_link_estimate.estimated_rate_mbps,
        front_to_back_tx_ms=front_to_back_tx_ms,
    )


def _pareto_frontier(candidates: Sequence[CandidateEvaluation]) -> List[CandidateEvaluation]:
    frontier: List[CandidateEvaluation] = []
    for candidate in candidates:
        dominated = False
        for other in candidates:
            if other is candidate:
                continue
            if (
                other.system_latency_ms <= candidate.system_latency_ms
                and other.gt_f1 >= candidate.gt_f1
                and (
                    other.system_latency_ms < candidate.system_latency_ms
                    or other.gt_f1 > candidate.gt_f1
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def _normalize(value: float, min_value: float, max_value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if max_value <= min_value:
        return 1.0
    return (value - min_value) / (max_value - min_value)


def _select_latency_first(candidates: Sequence[CandidateEvaluation]) -> CandidateEvaluation | None:
    feasible = [candidate for candidate in candidates if candidate.feasible and math.isfinite(candidate.system_latency_ms)]
    if not feasible:
        return None
    return min(feasible, key=lambda item: (item.system_latency_ms, -item.gt_f1, item.action_id, item.uav_id))


def _select_fidelity_first(candidates: Sequence[CandidateEvaluation]) -> CandidateEvaluation | None:
    feasible = [candidate for candidate in candidates if candidate.feasible and math.isfinite(candidate.gt_f1)]
    if not feasible:
        return None
    return max(feasible, key=lambda item: (item.gt_f1, -item.system_latency_ms, item.gt_ap50, item.uav_id))


def _select_balanced(candidates: Sequence[CandidateEvaluation]) -> CandidateEvaluation | None:
    feasible = [candidate for candidate in candidates if candidate.feasible and math.isfinite(candidate.system_latency_ms)]
    if not feasible:
        return None
    frontier = _pareto_frontier(feasible)
    latencies = [item.system_latency_ms for item in frontier if math.isfinite(item.system_latency_ms)]
    f1_values = [item.gt_f1 for item in frontier if math.isfinite(item.gt_f1)]
    min_latency = min(latencies) if latencies else 0.0
    max_latency = max(latencies) if latencies else 1.0
    min_f1 = min(f1_values) if f1_values else 0.0
    max_f1 = max(f1_values) if f1_values else 1.0

    def _score(item: CandidateEvaluation) -> tuple[float, float, float, str, str]:
        latency_score = 1.0 - _normalize(item.system_latency_ms, min_latency, max_latency)
        f1_score = _normalize(item.gt_f1, min_f1, max_f1)
        combined = 0.5 * latency_score + 0.5 * f1_score
        return (combined, f1_score, -item.system_latency_ms, item.action_id, item.uav_id)

    return max(frontier, key=_score)


def evaluate_scenario(scenario: FleetScenario, bank: PerformanceBank) -> SelectionResult:
    candidates: List[CandidateEvaluation] = []
    uav_by_id = {uav.uav_id: uav for uav in scenario.uavs}
    link_by_uav_id: Dict[str, LinkEstimate] = {}
    selected_uav_id = scenario.selected_uav_id.strip()
    for uav in scenario.uavs:
        if selected_uav_id and uav.uav_id != selected_uav_id:
            continue
        for action_id in uav.available_actions:
            link_estimate = estimate_uav_to_edge_link(
                uav_position_m=uav.position_m,
                uav_altitude_m=uav.altitude_m,
                edge_position_m=scenario.edge.position_m,
                edge_altitude_m=scenario.edge.altitude_m,
                cfg=scenario.link_model,
            )
            link_by_uav_id[uav.uav_id] = link_estimate
            queue_estimate = estimate_queue_delay(
                scenario=scenario,
                uav=uav,
                network_profile=link_estimate.network_profile,
                bank=bank,
            )
            record = bank.lookup(
                sender_device_id=uav.sender_device_id,
                network_profile=link_estimate.network_profile,
                sender_load_profile=uav.sender_load_profile,
                sender_load_kind=uav.sender_load_kind,
                receiver_load_profile=scenario.edge.receiver_load_profile,
                receiver_load_kind=scenario.edge.receiver_load_kind,
                action_id=action_id,
            )
            candidates.append(
                _record_to_candidate(
                    scenario=scenario,
                    uav=uav,
                    action_id=action_id,
                    link_estimate=link_estimate,
                    queue_estimate=queue_estimate,
                    record=record,
                )
            )

    if scenario.collaboration.enabled:
        for pair in scenario.collaboration.allowed_pairs:
            if pair.front_uav_id not in uav_by_id or pair.back_uav_id not in uav_by_id:
                continue
            if selected_uav_id and pair.front_uav_id != selected_uav_id:
                continue
            front_uav = uav_by_id[pair.front_uav_id]
            back_uav = uav_by_id[pair.back_uav_id]
            front_link_estimate = link_by_uav_id.get(front_uav.uav_id)
            if front_link_estimate is None:
                front_link_estimate = estimate_uav_to_edge_link(
                    uav_position_m=front_uav.position_m,
                    uav_altitude_m=front_uav.altitude_m,
                    edge_position_m=scenario.edge.position_m,
                    edge_altitude_m=scenario.edge.altitude_m,
                    cfg=scenario.link_model,
                )
            front_to_back_link_estimate = estimate_a2a_link(
                tx_position_m=front_uav.position_m,
                tx_altitude_m=front_uav.altitude_m,
                rx_position_m=back_uav.position_m,
                rx_altitude_m=back_uav.altitude_m,
                cfg=scenario.link_model,
            )
            front_to_back_network_profile = (
                pair.front_to_back_network_profile
                if pair.front_to_back_network_profile is not None
                else front_to_back_link_estimate.network_profile
            )
            feature_payload_bytes = (
                DEFAULT_SPLIT_FEATURE_PAYLOAD_BYTES
                if pair.feature_payload_bytes is None
                else pair.feature_payload_bytes
            )
            for action_id in pair.actions:
                front_queue_estimate = estimate_queue_delay(
                    scenario=scenario,
                    uav=front_uav,
                    network_profile=front_to_back_network_profile,
                    bank=bank,
                )
                back_queue_estimate = estimate_queue_delay(
                    scenario=scenario,
                    uav=back_uav,
                    network_profile=front_to_back_network_profile,
                    bank=bank,
                )
                front_record = bank.lookup_with_network_fallback(
                    sender_device_id=front_uav.sender_device_id,
                    network_profile=front_to_back_network_profile,
                    sender_load_profile=front_uav.sender_load_profile,
                    sender_load_kind=front_uav.sender_load_kind,
                    receiver_load_profile=scenario.edge.receiver_load_profile,
                    receiver_load_kind=scenario.edge.receiver_load_kind,
                    action_id=action_id,
                )
                back_record = bank.lookup_with_network_fallback(
                    sender_device_id=back_uav.sender_device_id,
                    network_profile=front_to_back_network_profile,
                    sender_load_profile=back_uav.sender_load_profile,
                    sender_load_kind=back_uav.sender_load_kind,
                    receiver_load_profile=scenario.edge.receiver_load_profile,
                    receiver_load_kind=scenario.edge.receiver_load_kind,
                    action_id=action_id,
                )
                candidates.append(
                    _record_to_collaboration_candidate(
                        scenario=scenario,
                        front_uav=front_uav,
                        back_uav=back_uav,
                        action_id=action_id,
                        front_link_estimate=front_link_estimate,
                        front_to_back_link_estimate=front_to_back_link_estimate,
                        front_to_back_network_profile=front_to_back_network_profile,
                        front_queue_estimate=front_queue_estimate,
                        back_queue_estimate=back_queue_estimate,
                        front_record=front_record,
                        back_record=back_record,
                        feature_payload_bytes=feature_payload_bytes,
                        return_latency_ms=pair.return_latency_ms,
                    )
                )

    winners = {
        "latency-first": _select_latency_first(candidates),
        "fidelity-first": _select_fidelity_first(candidates),
        "balanced": _select_balanced(candidates),
    }
    return SelectionResult(
        scenario_id=scenario.scenario_id,
        candidates=candidates,
        winners=winners,
    )


def candidate_to_dict(candidate: CandidateEvaluation) -> Dict[str, str]:
    payload = asdict(candidate)
    out: Dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(value, float):
            out[key] = "" if not math.isfinite(value) else f"{value:.6f}"
        elif isinstance(value, bool):
            out[key] = "true" if value else "false"
        else:
            out[key] = str(value)
    return out
