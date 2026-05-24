from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.link_models import LinkModelConfig
from swarm_selection.performance_bank import PerformanceBank, PerformanceRecord
from swarm_selection.scenario import (
    CollaborationPairSpec,
    CollaborationSpec,
    EdgeSpec,
    FleetScenario,
    TaskSpec,
    UavSpec,
)
from swarm_selection.selector import evaluate_scenario


def _record(
    *,
    device_id: str,
    action_id: str,
    e2e_mean_ms: float,
    preprocess_ms: float = 0.0,
    prefix_ms: float = 0.0,
    encode_ms: float = 0.0,
    decode_ms: float = 0.0,
    infer_ms: float = 0.0,
    post_ms: float = 0.0,
) -> PerformanceRecord:
    return PerformanceRecord(
        sender_device_id=device_id,
        network_profile="good",
        sender_load_profile="idle",
        sender_load_kind="none",
        receiver_load_profile="idle",
        receiver_load_kind="none",
        action_id=action_id,
        action_name=f"action_{action_id}",
        e2e_mean_ms=e2e_mean_ms,
        e2e_p95_ms=e2e_mean_ms,
        completed_ok_rate=1.0,
        strict_pass_rate=1.0,
        preprocess_mean_ms_sender=preprocess_ms,
        prefix_mean_ms_sender=prefix_ms,
        encode_mean_ms_sender=encode_ms,
        tx_mean_ms_uplink=0.0,
        decode_mean_ms_receiver=decode_ms,
        infer_mean_ms_receiver=infer_ms,
        post_mean_ms_receiver=post_ms,
        return_mean_ms_downlink=0.0,
        gt_precision=1.0,
        gt_recall=1.0,
        gt_f1=0.9,
        gt_ap50=0.9,
    )


class SwarmSelectionCollaborationTest(unittest.TestCase):
    def test_selected_uav_id_filters_joint_selection(self) -> None:
        scenario = FleetScenario(
            scenario_id="selected_uav_test",
            description="",
            edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
            task=TaskSpec(task_id="task", position_m=(0.0, 0.0), locality_penalty_ms_per_meter=0.0),
            link_model=LinkModelConfig(),
            uavs=(
                UavSpec(
                    uav_id="near_front",
                    sender_device_id="front_device",
                    position_m=(0.0, 0.0),
                    available_actions=("A0",),
                ),
                UavSpec(
                    uav_id="far_back",
                    sender_device_id="back_device",
                    position_m=(10.0, 0.0),
                    available_actions=("A0",),
                ),
            ),
            selected_uav_id="near_front",
        )
        bank = PerformanceBank(
            [
                _record(device_id="front_device", action_id="A0", e2e_mean_ms=100.0),
                _record(device_id="back_device", action_id="A0", e2e_mean_ms=10.0),
            ]
        )

        result = evaluate_scenario(scenario, bank)
        winner = result.winners["latency-first"]

        self.assertIsNotNone(winner)
        self.assertEqual(winner.uav_id, "near_front")
        self.assertEqual(len(result.candidates), 1)

    def test_split_collaboration_can_win_latency_first(self) -> None:
        scenario = FleetScenario(
            scenario_id="collab_test",
            description="",
            edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
            task=TaskSpec(task_id="task", position_m=(0.0, 0.0), locality_penalty_ms_per_meter=0.0),
            link_model=LinkModelConfig(),
            uavs=(
                UavSpec(
                    uav_id="near_front",
                    sender_device_id="front_device",
                    position_m=(0.0, 0.0),
                    available_actions=("A0",),
                ),
                UavSpec(
                    uav_id="far_back",
                    sender_device_id="back_device",
                    position_m=(10.0, 0.0),
                    available_actions=(),
                ),
            ),
            collaboration=CollaborationSpec(
                enabled=True,
                allowed_pairs=(
                    CollaborationPairSpec(
                        front_uav_id="near_front",
                        back_uav_id="far_back",
                        actions=("A2",),
                        feature_payload_bytes=0.0,
                    ),
                ),
            ),
        )
        bank = PerformanceBank(
            [
                _record(device_id="front_device", action_id="A0", e2e_mean_ms=100.0),
                _record(
                    device_id="front_device",
                    action_id="A2",
                    e2e_mean_ms=500.0,
                    preprocess_ms=5.0,
                    prefix_ms=7.0,
                    encode_ms=3.0,
                ),
                _record(
                    device_id="back_device",
                    action_id="A2",
                    e2e_mean_ms=500.0,
                    decode_ms=1.0,
                    infer_ms=2.0,
                    post_ms=3.0,
                ),
            ]
        )

        result = evaluate_scenario(scenario, bank)
        winner = result.winners["latency-first"]

        self.assertIsNotNone(winner)
        self.assertEqual(winner.execution_mode, "split_collab")
        self.assertEqual(winner.front_uav_id, "near_front")
        self.assertEqual(winner.back_uav_id, "far_back")
        self.assertEqual(winner.action_id, "A2")
        self.assertEqual(winner.system_latency_ms, 21.0)


if __name__ == "__main__":
    unittest.main()
