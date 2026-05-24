from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Sequence

from .link_models import estimate_a2a_link
from .performance_bank import PerformanceBank
from .scenario import FleetScenario, distance_m
from .system_costs import estimate_payload_tx_ms, estimate_queue_delay


@dataclass(frozen=True)
class QualityWeights:
    f1: float = 1.0
    precision: float = 0.0
    recall: float = 0.0
    small_recall: float = 0.0


@dataclass(frozen=True)
class CommunicationCostQualityRecord:
    scenario: str
    action_id: str
    action_name: str
    delta_f1: float
    delta_recall: float
    delta_small_recall: float
    extra_latency_ms: float
    extra_payload_bytes: float
    predicted_delta_quality: float
    delta_precision: float = 0.0


@dataclass(frozen=True)
class ActionGuard:
    min_delta_precision: float = -math.inf
    min_delta_recall: float = -math.inf
    min_delta_small_recall: float = -math.inf
    min_predicted_delta_quality: float = -math.inf
    min_utility: float = -math.inf


@dataclass(frozen=True)
class CommunicationDecision:
    scenario: str
    action_id: str
    action_name: str
    trigger_collaboration: bool
    predicted_delta_quality: float
    delta_precision: float
    precision_penalty: float
    extra_latency_ms: float
    extra_payload_bytes: float
    lambda_latency: float
    lambda_payload: float
    utility: float
    reason: str


@dataclass(frozen=True)
class PairCommunicationCandidate:
    scenario_id: str
    degradation_scenario: str
    front_uav_id: str
    back_uav_id: str
    action_id: str
    action_name: str
    trigger_collaboration: bool
    predicted_delta_quality: float
    delta_precision: float
    precision_penalty: float
    semantic_extra_latency_ms: float
    front_to_back_tx_ms: float
    front_queue_delay_ms: float
    back_queue_delay_ms: float
    pair_extra_latency_ms: float
    extra_payload_bytes: float
    lambda_latency: float
    lambda_payload: float
    utility: float
    link_type: str
    front_to_back_network_profile: str
    front_to_back_distance_m: float
    front_to_back_rate_mbps: float
    front_to_back_rtt_ms: float
    front_occupancy_state: int
    front_occupancy_name: str
    back_occupancy_state: int
    back_occupancy_name: str
    feasible: bool
    fail_reason: str


@dataclass(frozen=True)
class PairCommunicationSelection:
    scenario_id: str
    degradation_scenario: str
    selected_action_id: str
    selected_action_name: str
    selected_front_uav_id: str
    selected_back_uav_id: str
    selected_utility: float
    candidates: Sequence[PairCommunicationCandidate]


def _to_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def predict_delta_quality(
    *,
    delta_f1: float,
    delta_precision: float = 0.0,
    delta_recall: float,
    delta_small_recall: float,
    weights: QualityWeights,
) -> float:
    return (
        weights.f1 * delta_f1
        + weights.precision * delta_precision
        + weights.recall * delta_recall
        + weights.small_recall * delta_small_recall
    )


def precision_penalty_for_record(
    record: CommunicationCostQualityRecord,
    *,
    precision_penalty_weight: float = 0.0,
) -> float:
    if precision_penalty_weight <= 0.0 or not math.isfinite(record.delta_precision):
        return 0.0
    return precision_penalty_weight * max(0.0, -record.delta_precision)


def utility_for_record(
    record: CommunicationCostQualityRecord,
    *,
    lambda_latency: float,
    lambda_payload: float,
    precision_penalty_weight: float = 0.0,
) -> float:
    precision_penalty = precision_penalty_for_record(
        record,
        precision_penalty_weight=precision_penalty_weight,
    )
    return (
        record.predicted_delta_quality
        - precision_penalty
        - lambda_latency * record.extra_latency_ms
        - lambda_payload * record.extra_payload_bytes
    )


def _action_guard_for(
    action_guards: Mapping[str, ActionGuard] | None,
    action_id: str,
) -> ActionGuard:
    if not action_guards:
        return ActionGuard()
    return action_guards.get(action_id, ActionGuard())


def _metric_guard_fail_reasons(
    record: CommunicationCostQualityRecord,
    guard: ActionGuard,
) -> List[str]:
    checks = [
        ("delta_precision", record.delta_precision, guard.min_delta_precision),
        ("delta_recall", record.delta_recall, guard.min_delta_recall),
        ("delta_small_recall", record.delta_small_recall, guard.min_delta_small_recall),
        (
            "predicted_delta_quality",
            record.predicted_delta_quality,
            guard.min_predicted_delta_quality,
        ),
    ]
    fail_reasons: List[str] = []
    for field_name, value, threshold in checks:
        if math.isfinite(threshold) and (
            not math.isfinite(value) or value < threshold
        ):
            fail_reasons.append(f"action_guard_{field_name}_failed")
    return fail_reasons


def decide_collaboration(
    record: CommunicationCostQualityRecord,
    *,
    lambda_latency: float,
    lambda_payload: float,
    precision_penalty_weight: float = 0.0,
    min_delta_precision: float = -math.inf,
    min_utility: float = 0.0,
    action_guards: Mapping[str, ActionGuard] | None = None,
) -> CommunicationDecision:
    action_guard = _action_guard_for(action_guards, record.action_id)
    precision_guard_pass = (
        not math.isfinite(min_delta_precision)
        or record.delta_precision >= min_delta_precision
    )
    action_guard_failures = _metric_guard_fail_reasons(record, action_guard)
    precision_penalty = precision_penalty_for_record(
        record,
        precision_penalty_weight=precision_penalty_weight,
    )
    utility = utility_for_record(
        record,
        lambda_latency=lambda_latency,
        lambda_payload=lambda_payload,
        precision_penalty_weight=precision_penalty_weight,
    )
    utility_thresholds = [
        value
        for value in (min_utility, action_guard.min_utility)
        if math.isfinite(value)
    ]
    effective_min_utility = max(utility_thresholds) if utility_thresholds else -math.inf
    utility_guard_pass = (
        not math.isfinite(action_guard.min_utility)
        or (math.isfinite(utility) and utility > action_guard.min_utility)
    )
    trigger = (
        precision_guard_pass
        and not action_guard_failures
        and utility_guard_pass
        and math.isfinite(utility)
        and utility > effective_min_utility
    )
    if trigger:
        reason = "positive_incremental_utility"
        action_id = record.action_id
        action_name = record.action_name
    elif not precision_guard_pass:
        reason = "precision_guard_failed"
        action_id = "none"
        action_name = "local_only"
    elif action_guard_failures:
        reason = ",".join(action_guard_failures)
        action_id = "none"
        action_name = "local_only"
    elif not utility_guard_pass:
        reason = "action_guard_utility_failed"
        action_id = "none"
        action_name = "local_only"
    else:
        reason = "cost_exceeds_predicted_gain"
        action_id = "none"
        action_name = "local_only"

    return CommunicationDecision(
        scenario=record.scenario,
        action_id=action_id,
        action_name=action_name,
        trigger_collaboration=trigger,
        predicted_delta_quality=record.predicted_delta_quality,
        delta_precision=record.delta_precision,
        precision_penalty=precision_penalty,
        extra_latency_ms=record.extra_latency_ms,
        extra_payload_bytes=record.extra_payload_bytes,
        lambda_latency=lambda_latency,
        lambda_payload=lambda_payload,
        utility=utility,
        reason=reason,
    )


def build_records_from_delta_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    source_action_id: str,
    output_action_id: str,
    output_action_name: str,
    quality_weights: QualityWeights,
) -> List[CommunicationCostQualityRecord]:
    records: List[CommunicationCostQualityRecord] = []
    for row in rows:
        if str(row.get("action_id", "")) != source_action_id:
            continue
        delta_f1 = _to_float(row.get("delta_f1_vs_b0", row.get("delta_f1")))
        delta_precision = _to_float(
            row.get("delta_precision_vs_b0", row.get("delta_precision")),
            0.0,
        )
        delta_recall = _to_float(row.get("delta_recall_vs_b0", row.get("delta_recall")))
        delta_small_recall = _to_float(
            row.get("delta_small_recall_vs_b0", row.get("delta_small_recall"))
        )
        extra_latency_ms = _to_float(
            row.get("delta_latency_ms_vs_b0", row.get("extra_latency_ms"))
        )
        extra_payload_bytes = _to_float(
            row.get("delta_payload_bytes_vs_b0", row.get("extra_payload_bytes"))
        )
        records.append(
            CommunicationCostQualityRecord(
                scenario=str(row["scenario"]),
                action_id=output_action_id,
                action_name=output_action_name,
                delta_f1=delta_f1,
                delta_precision=delta_precision,
                delta_recall=delta_recall,
                delta_small_recall=delta_small_recall,
                extra_latency_ms=extra_latency_ms,
                extra_payload_bytes=extra_payload_bytes,
                predicted_delta_quality=predict_delta_quality(
                    delta_f1=delta_f1,
                    delta_precision=delta_precision,
                    delta_recall=delta_recall,
                    delta_small_recall=delta_small_recall,
                    weights=quality_weights,
                ),
            )
        )
    return records


def load_delta_rows(path: Path) -> List[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_communication_cost_quality_bank(path: Path) -> List[CommunicationCostQualityRecord]:
    records: List[CommunicationCostQualityRecord] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(
                CommunicationCostQualityRecord(
                    scenario=str(row["scenario"]),
                    action_id=str(row["action_id"]),
                    action_name=str(row["action_name"]),
                    delta_f1=_to_float(row.get("delta_f1")),
                    delta_precision=_to_float(row.get("delta_precision"), 0.0),
                    delta_recall=_to_float(row.get("delta_recall")),
                    delta_small_recall=_to_float(row.get("delta_small_recall")),
                    extra_latency_ms=_to_float(row.get("extra_latency_ms")),
                    extra_payload_bytes=_to_float(row.get("extra_payload_bytes")),
                    predicted_delta_quality=_to_float(row.get("predicted_delta_quality")),
                )
            )
    return records


def _select_communication_record(
    records: Sequence[CommunicationCostQualityRecord],
    *,
    degradation_scenario: str,
    action_id: str,
) -> CommunicationCostQualityRecord:
    for record in records:
        if record.scenario == degradation_scenario and record.action_id == action_id:
            return record
    raise KeyError(f"No communication bank record for scenario={degradation_scenario!r}, action_id={action_id!r}")


def _candidate_pairs(
    scenario: FleetScenario,
    *,
    pair_mode: str,
    front_uav_id: str,
    back_uav_id: str,
):
    uav_by_id = {uav.uav_id: uav for uav in scenario.uavs}
    selected_front = front_uav_id or scenario.selected_uav_id.strip()

    if pair_mode == "auto":
        use_allowed = scenario.collaboration.enabled and bool(scenario.collaboration.allowed_pairs)
    elif pair_mode == "allowed_pairs":
        use_allowed = True
    elif pair_mode == "all_directed":
        use_allowed = False
    else:
        raise ValueError(f"Unsupported pair_mode: {pair_mode!r}")

    if use_allowed:
        for pair in scenario.collaboration.allowed_pairs:
            if pair.front_uav_id not in uav_by_id or pair.back_uav_id not in uav_by_id:
                continue
            if selected_front and pair.front_uav_id != selected_front:
                continue
            if back_uav_id and pair.back_uav_id != back_uav_id:
                continue
            yield (
                uav_by_id[pair.front_uav_id],
                uav_by_id[pair.back_uav_id],
                pair.front_to_back_network_profile,
            )
        return

    for front_uav in scenario.uavs:
        if selected_front and front_uav.uav_id != selected_front:
            continue
        for back_uav in scenario.uavs:
            if front_uav.uav_id == back_uav.uav_id:
                continue
            if back_uav_id and back_uav.uav_id != back_uav_id:
                continue
            yield (front_uav, back_uav, None)


def evaluate_pair_communication_candidates(
    *,
    scenario: FleetScenario,
    performance_bank: PerformanceBank,
    communication_records: Sequence[CommunicationCostQualityRecord],
    degradation_scenario: str,
    action_id: str = "B3_TUNED",
    lambda_latency: float,
    lambda_payload: float,
    precision_penalty_weight: float = 0.0,
    min_delta_precision: float = -math.inf,
    min_utility: float = 0.0,
    action_guards: Mapping[str, ActionGuard] | None = None,
    pair_mode: str = "auto",
    front_uav_id: str = "",
    back_uav_id: str = "",
) -> List[PairCommunicationCandidate]:
    record = _select_communication_record(
        communication_records,
        degradation_scenario=degradation_scenario,
        action_id=action_id,
    )
    action_guard = _action_guard_for(action_guards, record.action_id)
    metric_guard_failures = _metric_guard_fail_reasons(record, action_guard)
    candidates: List[PairCommunicationCandidate] = []
    for front_uav, back_uav, network_profile_override in _candidate_pairs(
        scenario,
        pair_mode=pair_mode,
        front_uav_id=front_uav_id,
        back_uav_id=back_uav_id,
    ):
        link = estimate_a2a_link(
            tx_position_m=front_uav.position_m,
            tx_altitude_m=front_uav.altitude_m,
            rx_position_m=back_uav.position_m,
            rx_altitude_m=back_uav.altitude_m,
            cfg=scenario.link_model,
        )
        network_profile = network_profile_override or link.network_profile
        front_queue = estimate_queue_delay(
            scenario=scenario,
            uav=front_uav,
            network_profile=network_profile,
            bank=performance_bank,
        )
        back_queue = estimate_queue_delay(
            scenario=scenario,
            uav=back_uav,
            network_profile=network_profile,
            bank=performance_bank,
        )
        task_distance = distance_m(front_uav.position_m, scenario.task.position_m)
        feasible = task_distance <= scenario.task.service_radius_m
        fail_reasons: List[str] = []
        if not feasible:
            fail_reasons.append("front_task_out_of_range")
        if not front_queue.feasible:
            feasible = False
            fail_reasons.append(f"front_{front_queue.fail_reason}")
        if not back_queue.feasible:
            feasible = False
            fail_reasons.append(f"back_{back_queue.fail_reason}")
        if math.isfinite(min_delta_precision) and record.delta_precision < min_delta_precision:
            feasible = False
            fail_reasons.append("precision_guard_failed")
        if metric_guard_failures:
            feasible = False
            fail_reasons.extend(metric_guard_failures)

        front_to_back_tx_ms = estimate_payload_tx_ms(record.extra_payload_bytes, link)
        semantic_extra_latency_ms = max(0.0, record.extra_latency_ms)
        pair_extra_latency_ms = (
            semantic_extra_latency_ms
            + front_to_back_tx_ms
            + front_queue.queue_delay_ms
            + back_queue.queue_delay_ms
            if feasible
            else float("nan")
        )
        precision_penalty = precision_penalty_for_record(
            record,
            precision_penalty_weight=precision_penalty_weight,
        )
        utility = (
            record.predicted_delta_quality
            - precision_penalty
            - lambda_latency * pair_extra_latency_ms
            - lambda_payload * record.extra_payload_bytes
            if feasible
            else float("nan")
        )
        if (
            feasible
            and math.isfinite(action_guard.min_utility)
            and (not math.isfinite(utility) or utility <= action_guard.min_utility)
        ):
            feasible = False
            fail_reasons.append("action_guard_utility_failed")
        trigger = feasible and math.isfinite(utility) and utility > min_utility
        candidates.append(
            PairCommunicationCandidate(
                scenario_id=scenario.scenario_id,
                degradation_scenario=degradation_scenario,
                front_uav_id=front_uav.uav_id,
                back_uav_id=back_uav.uav_id,
                action_id=record.action_id,
                action_name=record.action_name,
                trigger_collaboration=trigger,
                predicted_delta_quality=record.predicted_delta_quality,
                delta_precision=record.delta_precision,
                precision_penalty=precision_penalty,
                semantic_extra_latency_ms=semantic_extra_latency_ms,
                front_to_back_tx_ms=front_to_back_tx_ms,
                front_queue_delay_ms=front_queue.queue_delay_ms,
                back_queue_delay_ms=back_queue.queue_delay_ms,
                pair_extra_latency_ms=pair_extra_latency_ms,
                extra_payload_bytes=record.extra_payload_bytes,
                lambda_latency=lambda_latency,
                lambda_payload=lambda_payload,
                utility=utility,
                link_type=link.link_type,
                front_to_back_network_profile=network_profile,
                front_to_back_distance_m=link.horizontal_distance_m,
                front_to_back_rate_mbps=link.estimated_rate_mbps,
                front_to_back_rtt_ms=link.estimated_rtt_ms,
                front_occupancy_state=front_queue.occupancy_state,
                front_occupancy_name=front_queue.occupancy_name,
                back_occupancy_state=back_queue.occupancy_state,
                back_occupancy_name=back_queue.occupancy_name,
                feasible=feasible,
                fail_reason=",".join(fail_reasons),
            )
        )
    return candidates


def select_pair_communication_action(
    *,
    scenario_id: str,
    degradation_scenario: str,
    candidates: Sequence[PairCommunicationCandidate],
    min_utility: float = 0.0,
) -> PairCommunicationSelection:
    feasible = [
        candidate for candidate in candidates
        if candidate.feasible
        and math.isfinite(candidate.utility)
        and candidate.utility > min_utility
    ]
    if not feasible:
        return PairCommunicationSelection(
            scenario_id=scenario_id,
            degradation_scenario=degradation_scenario,
            selected_action_id="none",
            selected_action_name="local_only",
            selected_front_uav_id="none",
            selected_back_uav_id="none",
            selected_utility=0.0,
            candidates=candidates,
        )
    winner = max(
        feasible,
        key=lambda item: (
            item.utility,
            -item.pair_extra_latency_ms,
            item.front_uav_id,
            item.back_uav_id,
        ),
    )
    return PairCommunicationSelection(
        scenario_id=scenario_id,
        degradation_scenario=degradation_scenario,
        selected_action_id=winner.action_id,
        selected_action_name=winner.action_name,
        selected_front_uav_id=winner.front_uav_id,
        selected_back_uav_id=winner.back_uav_id,
        selected_utility=winner.utility,
        candidates=candidates,
    )


def pair_candidate_to_dict(candidate: PairCommunicationCandidate) -> dict[str, str]:
    out: dict[str, str] = {}
    for field in candidate.__dataclass_fields__:
        if field == "lambda_latency":
            out[field] = f"{candidate.lambda_latency:.8f}"
        elif field == "lambda_payload":
            out[field] = f"{candidate.lambda_payload:.10f}"
        else:
            out[field] = _fmt(getattr(candidate, field))
    return out


def write_records_csv(path: Path, records: Sequence[CommunicationCostQualityRecord]) -> None:
    fieldnames = [
        "scenario",
        "action_id",
        "action_name",
        "delta_f1",
        "delta_precision",
        "delta_recall",
        "delta_small_recall",
        "extra_latency_ms",
        "extra_payload_bytes",
        "predicted_delta_quality",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({field: _fmt(getattr(record, field)) for field in fieldnames})


def write_decisions_csv(path: Path, decisions: Sequence[CommunicationDecision]) -> None:
    fieldnames = [
        "scenario",
        "selected_action_id",
        "selected_action_name",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for decision in decisions:
            writer.writerow(
                {
                    "scenario": decision.scenario,
                    "selected_action_id": decision.action_id,
                    "selected_action_name": decision.action_name,
                    "trigger_collaboration": _fmt(decision.trigger_collaboration),
                    "predicted_delta_quality": _fmt(decision.predicted_delta_quality),
                    "delta_precision": _fmt(decision.delta_precision),
                    "precision_penalty": _fmt(decision.precision_penalty),
                    "extra_latency_ms": _fmt(decision.extra_latency_ms),
                    "extra_payload_bytes": _fmt(decision.extra_payload_bytes),
                    "lambda_latency": f"{decision.lambda_latency:.8f}",
                    "lambda_payload": f"{decision.lambda_payload:.10f}",
                    "utility": _fmt(decision.utility),
                    "reason": decision.reason,
                }
            )
