from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .link_models import LinkModelConfig

Position2D = Tuple[float, float]
DEFAULT_QUEUE_RESIDUAL_FACTOR = 0.5
OCCUPANCY_STATES = {0, 1, 2}


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    position_m: Position2D
    altitude_m: float = 0.0
    service_radius_m: float = math.inf
    locality_penalty_ms_per_meter: float = 0.0


@dataclass(frozen=True)
class EdgeSpec:
    edge_id: str
    position_m: Position2D
    altitude_m: float = 0.0
    receiver_device_id: str = "server_remote"
    receiver_load_profile: str = "idle"
    receiver_load_kind: str = "none"


@dataclass(frozen=True)
class UavSpec:
    uav_id: str
    sender_device_id: str
    sender_load_profile: str = "idle"
    sender_load_kind: str = "none"
    position_m: Position2D = (0.0, 0.0)
    altitude_m: float = 60.0
    available_actions: Tuple[str, ...] = ("A0", "A2", "A3", "A4")
    occupancy_state: int = 0
    occupancy_probs: Dict[int, float] = field(default_factory=dict)
    queue_residual_factor: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class CollaborationPairSpec:
    front_uav_id: str
    back_uav_id: str
    actions: Tuple[str, ...] = ("A2",)
    front_to_back_network_profile: str | None = None
    feature_payload_bytes: float | None = None
    return_latency_ms: float = 0.0
    notes: str = ""


@dataclass(frozen=True)
class CollaborationSpec:
    enabled: bool = False
    allowed_pairs: Tuple[CollaborationPairSpec, ...] = ()


@dataclass(frozen=True)
class FleetScenario:
    scenario_id: str
    description: str
    edge: EdgeSpec
    task: TaskSpec
    link_model: LinkModelConfig
    uavs: Tuple[UavSpec, ...]
    queue_residual_factor: float = DEFAULT_QUEUE_RESIDUAL_FACTOR
    selected_uav_id: str = ""
    collaboration: CollaborationSpec = field(default_factory=CollaborationSpec)


def _parse_position(raw: List[float]) -> Position2D:
    if len(raw) != 2:
        raise ValueError(f"position_m must have two floats, got {raw!r}")
    return (float(raw[0]), float(raw[1]))


def _parse_occupancy_state(raw: object, *, context: str) -> int:
    value = int(raw)
    if value not in OCCUPANCY_STATES:
        raise ValueError(f"{context}.occupancy_state must be one of 0, 1, 2; got {raw!r}")
    return value


def _parse_occupancy_probs(raw: object, *, context: str) -> Dict[int, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{context}.occupancy_probs must be an object mapping 0/1/2 to probabilities")
    out: Dict[int, float] = {}
    for key, value in raw.items():
        state = _parse_occupancy_state(key, context=f"{context}.occupancy_probs")
        prob = float(value)
        if prob < 0.0:
            raise ValueError(f"{context}.occupancy_probs[{state}] must be non-negative; got {prob}")
        out[state] = prob
    if out and sum(out.values()) <= 0.0:
        raise ValueError(f"{context}.occupancy_probs must have a positive probability sum")
    return out


def _parse_optional_residual_factor(raw: object, *, context: str) -> float | None:
    if raw is None:
        return None
    value = float(raw)
    if value < 0.0:
        raise ValueError(f"{context}.queue_residual_factor must be non-negative; got {value}")
    return value


def _parse_collaboration(raw: object) -> CollaborationSpec:
    if raw is None:
        return CollaborationSpec()
    if not isinstance(raw, dict):
        raise ValueError("collaboration must be an object when provided")

    enabled = bool(raw.get("enabled", False))
    pair_payloads = raw.get("allowed_pairs", ())
    if pair_payloads is None:
        pair_payloads = ()
    if not isinstance(pair_payloads, list):
        raise ValueError("collaboration.allowed_pairs must be a list when provided")

    pairs = []
    for idx, item in enumerate(pair_payloads):
        if not isinstance(item, dict):
            raise ValueError(f"collaboration.allowed_pairs[{idx}] must be an object")
        actions = tuple(str(action) for action in item.get("actions", ["A2"]))
        if not actions:
            raise ValueError(f"collaboration.allowed_pairs[{idx}].actions must not be empty")
        feature_payload_raw = item.get("feature_payload_bytes")
        feature_payload_bytes = None if feature_payload_raw is None else float(feature_payload_raw)
        if feature_payload_bytes is not None and feature_payload_bytes < 0.0:
            raise ValueError(f"collaboration.allowed_pairs[{idx}].feature_payload_bytes must be non-negative")
        pairs.append(
            CollaborationPairSpec(
                front_uav_id=str(item["front_uav_id"]),
                back_uav_id=str(item["back_uav_id"]),
                actions=actions,
                front_to_back_network_profile=(
                    None
                    if item.get("front_to_back_network_profile") is None
                    else str(item["front_to_back_network_profile"])
                ),
                feature_payload_bytes=feature_payload_bytes,
                return_latency_ms=float(item.get("return_latency_ms", 0.0)),
                notes=str(item.get("notes", "")),
            )
        )
    return CollaborationSpec(enabled=enabled, allowed_pairs=tuple(pairs))


def load_scenario(path: Path) -> FleetScenario:
    payload = json.loads(path.read_text(encoding="utf-8"))
    edge_payload = payload["edge"]
    task_payload = payload["task"]
    link_payload = payload.get("link_model", {})
    uavs_payload = payload["uavs"]
    occupancy_model_payload = payload.get("occupancy_model", {})
    if occupancy_model_payload is None:
        occupancy_model_payload = {}
    if not isinstance(occupancy_model_payload, dict):
        raise ValueError("occupancy_model must be an object when provided")
    scenario_queue_residual_factor = _parse_optional_residual_factor(
        payload.get("queue_residual_factor", occupancy_model_payload.get("queue_residual_factor", DEFAULT_QUEUE_RESIDUAL_FACTOR)),
        context="scenario",
    )
    if scenario_queue_residual_factor is None:
        scenario_queue_residual_factor = DEFAULT_QUEUE_RESIDUAL_FACTOR

    edge = EdgeSpec(
        edge_id=str(edge_payload["edge_id"]),
        position_m=_parse_position(edge_payload["position_m"]),
        altitude_m=float(edge_payload.get("altitude_m", 0.0)),
        receiver_device_id=str(edge_payload.get("receiver_device_id", "server_remote")),
        receiver_load_profile=str(edge_payload.get("receiver_load_profile", "idle")),
        receiver_load_kind=str(edge_payload.get("receiver_load_kind", "none")),
    )
    task = TaskSpec(
        task_id=str(task_payload["task_id"]),
        position_m=_parse_position(task_payload["position_m"]),
        altitude_m=float(task_payload.get("altitude_m", 0.0)),
        service_radius_m=float(task_payload.get("service_radius_m", math.inf)),
        locality_penalty_ms_per_meter=float(task_payload.get("locality_penalty_ms_per_meter", 0.0)),
    )
    link_model = LinkModelConfig(
        environment_type=str(link_payload.get("environment_type", "suburban")),
        carrier_freq_ghz=float(link_payload.get("carrier_freq_ghz", 2.4)),
        reference_bandwidth_mhz=float(link_payload.get("reference_bandwidth_mhz", 20.0)),
        tx_power_dbm=float(link_payload.get("tx_power_dbm", 23.0)),
        noise_floor_dbm=float(link_payload.get("noise_floor_dbm", -89.0)),
        good_rate_threshold_mbps=float(link_payload.get("good_rate_threshold_mbps", 40.0)),
        medium_rate_threshold_mbps=float(link_payload.get("medium_rate_threshold_mbps", 10.0)),
        good_rtt_threshold_ms=float(link_payload.get("good_rtt_threshold_ms", 30.0)),
        medium_rtt_threshold_ms=float(link_payload.get("medium_rtt_threshold_ms", 90.0)),
        airborne_altitude_threshold_m=float(link_payload.get("airborne_altitude_threshold_m", 30.0)),
        a2a_base_los_probability=float(link_payload.get("a2a_base_los_probability", 0.95)),
        a2a_nlos_excess_loss_db=float(link_payload.get("a2a_nlos_excess_loss_db", 3.0)),
    )
    uavs = tuple(
        UavSpec(
            uav_id=str(item["uav_id"]),
            sender_device_id=str(item["sender_device_id"]),
            sender_load_profile=str(item.get("sender_load_profile", "idle")),
            sender_load_kind=str(item.get("sender_load_kind", "none")),
            position_m=_parse_position(item["position_m"]),
            altitude_m=float(item.get("altitude_m", 60.0)),
            available_actions=tuple(str(action) for action in item.get("available_actions", ["A0", "A2", "A3", "A4"])),
            occupancy_state=_parse_occupancy_state(item.get("occupancy_state", 0), context=str(item["uav_id"])),
            occupancy_probs=_parse_occupancy_probs(item.get("occupancy_probs"), context=str(item["uav_id"])),
            queue_residual_factor=_parse_optional_residual_factor(
                item.get("queue_residual_factor"),
                context=str(item["uav_id"]),
            ),
            notes=str(item.get("notes", "")),
        )
        for item in uavs_payload
    )
    selected_uav_id = str(payload.get("selected_uav_id", "")).strip()
    if selected_uav_id and all(uav.uav_id != selected_uav_id for uav in uavs):
        raise ValueError(f"selected_uav_id must match one of the configured uavs; got {selected_uav_id!r}")

    return FleetScenario(
        scenario_id=str(payload["scenario_id"]),
        description=str(payload.get("description", "")),
        edge=edge,
        task=task,
        link_model=link_model,
        uavs=uavs,
        queue_residual_factor=scenario_queue_residual_factor,
        selected_uav_id=selected_uav_id,
        collaboration=_parse_collaboration(payload.get("collaboration")),
    )


def distance_m(a: Position2D, b: Position2D) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return math.hypot(dx, dy)
