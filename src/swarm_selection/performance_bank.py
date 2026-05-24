from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _parse_float(value: str) -> float:
    if value == "" or value is None:
        return float("nan")
    return float(value)


@dataclass(frozen=True)
class PerformanceRecord:
    sender_device_id: str
    network_profile: str
    sender_load_profile: str
    sender_load_kind: str
    receiver_load_profile: str
    receiver_load_kind: str
    action_id: str
    action_name: str
    e2e_mean_ms: float
    e2e_p95_ms: float
    completed_ok_rate: float
    strict_pass_rate: float
    preprocess_mean_ms_sender: float
    prefix_mean_ms_sender: float
    encode_mean_ms_sender: float
    tx_mean_ms_uplink: float
    decode_mean_ms_receiver: float
    infer_mean_ms_receiver: float
    post_mean_ms_receiver: float
    return_mean_ms_downlink: float
    gt_precision: float
    gt_recall: float
    gt_f1: float
    gt_ap50: float
    sender_energy_j: float = float("nan")
    receiver_energy_j: float = float("nan")
    total_energy_j: float = float("nan")

    @property
    def sender_front_ms(self) -> float:
        return (
            self.preprocess_mean_ms_sender
            + self.prefix_mean_ms_sender
            + self.encode_mean_ms_sender
        )


class PerformanceBank:
    def __init__(self, records: Iterable[PerformanceRecord]) -> None:
        self.records: List[PerformanceRecord] = list(records)
        self._index: Dict[Tuple[str, str, str, str, str, str, str], PerformanceRecord] = {}
        for record in self.records:
            key = self._key(
                sender_device_id=record.sender_device_id,
                network_profile=record.network_profile,
                sender_load_profile=record.sender_load_profile,
                sender_load_kind=record.sender_load_kind,
                receiver_load_profile=record.receiver_load_profile,
                receiver_load_kind=record.receiver_load_kind,
                action_id=record.action_id,
            )
            self._index[key] = record

    @staticmethod
    def _key(
        *,
        sender_device_id: str,
        network_profile: str,
        sender_load_profile: str,
        sender_load_kind: str,
        receiver_load_profile: str,
        receiver_load_kind: str,
        action_id: str,
    ) -> Tuple[str, str, str, str, str, str, str]:
        return (
            sender_device_id,
            network_profile,
            sender_load_profile,
            sender_load_kind,
            receiver_load_profile,
            receiver_load_kind,
            action_id,
        )

    def lookup(
        self,
        *,
        sender_device_id: str,
        network_profile: str,
        sender_load_profile: str,
        sender_load_kind: str,
        receiver_load_profile: str,
        receiver_load_kind: str,
        action_id: str,
    ) -> Optional[PerformanceRecord]:
        return self._index.get(
            self._key(
                sender_device_id=sender_device_id,
                network_profile=network_profile,
                sender_load_profile=sender_load_profile,
                sender_load_kind=sender_load_kind,
                receiver_load_profile=receiver_load_profile,
                receiver_load_kind=receiver_load_kind,
                action_id=action_id,
            )
        )

    def lookup_with_network_fallback(
        self,
        *,
        sender_device_id: str,
        network_profile: str,
        sender_load_profile: str,
        sender_load_kind: str,
        receiver_load_profile: str,
        receiver_load_kind: str,
        action_id: str,
    ) -> Optional[PerformanceRecord]:
        profile_order: List[str] = []
        for profile in (network_profile, "good", "none"):
            if profile not in profile_order:
                profile_order.append(profile)
        for profile in profile_order:
            record = self.lookup(
                sender_device_id=sender_device_id,
                network_profile=profile,
                sender_load_profile=sender_load_profile,
                sender_load_kind=sender_load_kind,
                receiver_load_profile=receiver_load_profile,
                receiver_load_kind=receiver_load_kind,
                action_id=action_id,
            )
            if record is not None:
                return record

        for record in self.records:
            if (
                record.sender_device_id == sender_device_id
                and record.sender_load_profile == sender_load_profile
                and record.sender_load_kind == sender_load_kind
                and record.receiver_load_profile == receiver_load_profile
                and record.receiver_load_kind == receiver_load_kind
                and record.action_id == action_id
            ):
                return record
        return None


def load_performance_bank(path: Path) -> PerformanceBank:
    records: List[PerformanceRecord] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(
                PerformanceRecord(
                    sender_device_id=str(row["sender_device_id"]),
                    network_profile=str(row["network_profile"]),
                    sender_load_profile=str(row["sender_load_profile"]),
                    sender_load_kind=str(row["sender_load_kind"]),
                    receiver_load_profile=str(row["receiver_load_profile"]),
                    receiver_load_kind=str(row["receiver_load_kind"]),
                    action_id=str(row["action_id"]),
                    action_name=str(row["action_name"]),
                    e2e_mean_ms=_parse_float(row["e2e_mean_ms"]),
                    e2e_p95_ms=_parse_float(row["e2e_p95_ms"]),
                    completed_ok_rate=_parse_float(row["completed_ok_rate"]),
                    strict_pass_rate=_parse_float(row["strict_pass_rate"]),
                    preprocess_mean_ms_sender=_parse_float(row["preprocess_mean_ms_sender"]),
                    prefix_mean_ms_sender=_parse_float(row["prefix_mean_ms_sender"]),
                    encode_mean_ms_sender=_parse_float(row["encode_mean_ms_sender"]),
                    tx_mean_ms_uplink=_parse_float(row["tx_mean_ms_uplink"]),
                    decode_mean_ms_receiver=_parse_float(row["decode_mean_ms_receiver"]),
                    infer_mean_ms_receiver=_parse_float(row["infer_mean_ms_receiver"]),
                    post_mean_ms_receiver=_parse_float(row["post_mean_ms_receiver"]),
                    return_mean_ms_downlink=_parse_float(row["return_mean_ms_downlink"]),
                    gt_precision=_parse_float(row.get("gt_precision", "")),
                    gt_recall=_parse_float(row.get("gt_recall", "")),
                    gt_f1=_parse_float(row.get("gt_f1", "")),
                    gt_ap50=_parse_float(row.get("gt_ap50", "")),
                    sender_energy_j=_parse_float(row.get("sender_energy_j", "")),
                    receiver_energy_j=_parse_float(row.get("receiver_energy_j", "")),
                    total_energy_j=_parse_float(row.get("total_energy_j", "")),
                )
            )
    return PerformanceBank(records)
