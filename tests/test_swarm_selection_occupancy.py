from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.link_models import LinkModelConfig
from swarm_selection.performance_bank import PerformanceBank, PerformanceRecord
from swarm_selection.scenario import EdgeSpec, FleetScenario, TaskSpec, UavSpec
from swarm_selection.selector import evaluate_scenario


def _record(
    action_id: str,
    e2e_mean_ms: float,
    *,
    preprocess_ms: float = 0.0,
    prefix_ms: float = 0.0,
    encode_ms: float = 0.0,
) -> PerformanceRecord:
    return PerformanceRecord(
        sender_device_id="test_device",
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
        decode_mean_ms_receiver=0.0,
        infer_mean_ms_receiver=0.0,
        post_mean_ms_receiver=0.0,
        return_mean_ms_downlink=0.0,
        gt_precision=1.0,
        gt_recall=1.0,
        gt_f1=1.0,
        gt_ap50=1.0,
    )


def _scenario(
    occupancy_state: int,
    residual_factor: float = 0.5,
    *,
    available_actions: tuple[str, ...] = ("A0",),
) -> FleetScenario:
    return FleetScenario(
        scenario_id="test",
        description="",
        edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
        task=TaskSpec(task_id="task", position_m=(0.0, 0.0), locality_penalty_ms_per_meter=0.0),
        link_model=LinkModelConfig(),
        uavs=(
            UavSpec(
                uav_id="uav",
                sender_device_id="test_device",
                position_m=(0.0, 0.0),
                available_actions=available_actions,
                occupancy_state=occupancy_state,
            ),
        ),
        queue_residual_factor=residual_factor,
    )


class SwarmSelectionOccupancyTest(unittest.TestCase):
    def test_idle_has_zero_queue_delay(self) -> None:
        bank = PerformanceBank([_record("A0", 100.0), _record("A2", 200.0, prefix_ms=34.0)])
        candidate = evaluate_scenario(_scenario(0), bank).candidates[0]

        self.assertEqual(candidate.occupancy_name, "idle")
        self.assertEqual(candidate.queue_delay_ms, 0.0)
        self.assertEqual(candidate.system_latency_ms, 100.0)

    def test_busy_full_yolo_uses_a0_e2e_residual(self) -> None:
        bank = PerformanceBank([_record("A0", 100.0), _record("A2", 200.0, prefix_ms=34.0)])
        candidate = evaluate_scenario(_scenario(1), bank).candidates[0]

        self.assertEqual(candidate.occupancy_name, "busy_full_yolo")
        self.assertEqual(candidate.occupancy_service_action_id, "A0")
        self.assertEqual(candidate.occupied_service_ms, 100.0)
        self.assertEqual(candidate.queue_delay_ms, 50.0)
        self.assertEqual(candidate.system_latency_ms, 150.0)

    def test_busy_split_front_uses_a2_prefix_residual(self) -> None:
        bank = PerformanceBank(
            [
                _record("A0", 100.0),
                _record("A2", 200.0, preprocess_ms=20.0, prefix_ms=34.0, encode_ms=7.0),
            ]
        )
        candidate = evaluate_scenario(_scenario(2), bank).candidates[0]

        self.assertEqual(candidate.occupancy_name, "busy_split_front")
        self.assertEqual(candidate.occupancy_service_action_id, "A2")
        self.assertEqual(candidate.occupied_service_ms, 34.0)
        self.assertEqual(candidate.queue_delay_ms, 17.0)
        self.assertEqual(candidate.system_latency_ms, 117.0)

    def test_missing_queue_source_marks_candidate_infeasible(self) -> None:
        bank = PerformanceBank([_record("A0", 100.0)])
        candidate = evaluate_scenario(_scenario(2), bank).candidates[0]

        self.assertFalse(candidate.feasible)
        self.assertIn("missing_queue_service_record", candidate.fail_reason)
        self.assertTrue(math.isnan(candidate.system_latency_ms))

if __name__ == "__main__":
    unittest.main()
