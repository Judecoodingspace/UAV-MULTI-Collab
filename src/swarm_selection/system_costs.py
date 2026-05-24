from __future__ import annotations

import math
from dataclasses import dataclass

from .link_models import LinkEstimate
from .performance_bank import PerformanceBank
from .scenario import FleetScenario


OCCUPANCY_NAMES = {
    0: "idle",
    1: "busy_full_yolo",
    2: "busy_split_front",
}
OCCUPANCY_SERVICE_ACTIONS = {
    1: "A0",
    2: "A2",
}
DEFAULT_SPLIT_FEATURE_PAYLOAD_BYTES = 573_452.0


@dataclass(frozen=True)
class QueueDelayEstimate:
    occupancy_state: int
    occupancy_name: str
    occupancy_service_action_id: str
    occupied_service_ms: float
    queue_residual_factor: float
    queue_delay_ms: float
    feasible: bool
    fail_reason: str


def effective_queue_residual_factor(scenario: FleetScenario, uav) -> float:
    if uav.queue_residual_factor is not None:
        return uav.queue_residual_factor
    return scenario.queue_residual_factor


def estimate_queue_delay(
    *,
    scenario: FleetScenario,
    uav,
    network_profile: str,
    bank: PerformanceBank,
) -> QueueDelayEstimate:
    occupancy_state = int(uav.occupancy_state)
    occupancy_name = OCCUPANCY_NAMES.get(occupancy_state, f"unknown_{occupancy_state}")
    residual_factor = effective_queue_residual_factor(scenario, uav)

    if occupancy_state == 0:
        return QueueDelayEstimate(
            occupancy_state=occupancy_state,
            occupancy_name=occupancy_name,
            occupancy_service_action_id="none",
            occupied_service_ms=0.0,
            queue_residual_factor=residual_factor,
            queue_delay_ms=0.0,
            feasible=True,
            fail_reason="",
        )

    service_action_id = OCCUPANCY_SERVICE_ACTIONS.get(occupancy_state, "")
    record = bank.lookup_with_network_fallback(
        sender_device_id=uav.sender_device_id,
        network_profile=network_profile,
        sender_load_profile=uav.sender_load_profile,
        sender_load_kind=uav.sender_load_kind,
        receiver_load_profile=scenario.edge.receiver_load_profile,
        receiver_load_kind=scenario.edge.receiver_load_kind,
        action_id=service_action_id,
    )
    if record is None:
        return QueueDelayEstimate(
            occupancy_state=occupancy_state,
            occupancy_name=occupancy_name,
            occupancy_service_action_id=service_action_id,
            occupied_service_ms=float("nan"),
            queue_residual_factor=residual_factor,
            queue_delay_ms=float("nan"),
            feasible=False,
            fail_reason="missing_queue_service_record",
        )

    occupied_service_ms = (
        record.e2e_mean_ms if occupancy_state == 1 else record.prefix_mean_ms_sender
    )
    if not math.isfinite(occupied_service_ms):
        return QueueDelayEstimate(
            occupancy_state=occupancy_state,
            occupancy_name=occupancy_name,
            occupancy_service_action_id=service_action_id,
            occupied_service_ms=occupied_service_ms,
            queue_residual_factor=residual_factor,
            queue_delay_ms=float("nan"),
            feasible=False,
            fail_reason="missing_queue_service_record",
        )

    return QueueDelayEstimate(
        occupancy_state=occupancy_state,
        occupancy_name=occupancy_name,
        occupancy_service_action_id=service_action_id,
        occupied_service_ms=occupied_service_ms,
        queue_residual_factor=residual_factor,
        queue_delay_ms=residual_factor * occupied_service_ms,
        feasible=True,
        fail_reason="",
    )


def estimate_payload_tx_ms(payload_bytes: float, link_estimate: LinkEstimate) -> float:
    if payload_bytes <= 0.0:
        return 0.0
    rate_mbps = max(link_estimate.estimated_rate_mbps, 1e-9)
    serialization_ms = payload_bytes * 8.0 / (rate_mbps * 1_000_000.0) * 1000.0
    return serialization_ms + 0.5 * link_estimate.estimated_rtt_ms
