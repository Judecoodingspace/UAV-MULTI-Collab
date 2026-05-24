from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.communication_assignment import (  # noqa: E402
    AssignmentConstraints,
    FrontRequest,
    capacity_aware_greedy_assignment,
    global_matching_assignment,
    independent_greedy_assignment,
    min_cost_flow_assignment,
)
from swarm_selection.communication_selector import PairCommunicationCandidate  # noqa: E402


def _candidate(
    *,
    front: str,
    back: str,
    utility: float,
    degradation: str = "occlusion",
    action_id: str = "B3_TUNED",
) -> PairCommunicationCandidate:
    return PairCommunicationCandidate(
        scenario_id="assignment_test",
        degradation_scenario=degradation,
        front_uav_id=front,
        back_uav_id=back,
        action_id=action_id,
        action_name=action_id.lower(),
        trigger_collaboration=True,
        predicted_delta_quality=utility,
        delta_precision=0.0,
        precision_penalty=0.0,
        semantic_extra_latency_ms=5.0,
        front_to_back_tx_ms=5.0,
        front_queue_delay_ms=0.0,
        back_queue_delay_ms=0.0,
        pair_extra_latency_ms=10.0,
        extra_payload_bytes=1000.0,
        lambda_latency=0.0,
        lambda_payload=0.0,
        utility=utility,
        link_type="a2a",
        front_to_back_network_profile="good",
        front_to_back_distance_m=10.0,
        front_to_back_rate_mbps=100.0,
        front_to_back_rtt_ms=5.0,
        front_occupancy_state=0,
        front_occupancy_name="idle",
        back_occupancy_state=0,
        back_occupancy_name="idle",
        feasible=True,
        fail_reason="",
    )


class CommunicationAssignmentTest(unittest.TestCase):
    def test_independent_greedy_can_overbook_shared_back(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.10),
            _candidate(front="front_a", back="back_slow", utility=0.09),
            _candidate(front="front_b", back="back_fast", utility=0.08),
            _candidate(front="front_b", back="back_slow", utility=0.07),
        ]
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_fast": 1, "back_slow": 1},
        )

        result = independent_greedy_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertEqual(result.selected_count, 2)
        self.assertEqual(result.accepted_count, 2)
        self.assertEqual(result.capacity_violation_count, 1)
        self.assertEqual(result.max_back_load, 2)
        self.assertEqual([item.back_uav_id for item in result.assignments], ["back_fast", "back_fast"])

    def test_capacity_aware_greedy_uses_backup_back(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.10),
            _candidate(front="front_a", back="back_slow", utility=0.09),
            _candidate(front="front_b", back="back_fast", utility=0.08),
            _candidate(front="front_b", back="back_slow", utility=0.07),
        ]
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_fast": 1, "back_slow": 1},
        )

        result = capacity_aware_greedy_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertEqual(result.accepted_count, 2)
        self.assertEqual(result.capacity_violation_count, 0)
        self.assertEqual(sorted(item.back_uav_id for item in result.assignments), ["back_fast", "back_slow"])

    def test_global_matching_is_at_least_capacity_greedy(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.10),
            _candidate(front="front_a", back="back_slow", utility=0.09),
            _candidate(front="front_b", back="back_fast", utility=0.08),
            _candidate(front="front_b", back="back_slow", utility=0.07),
        ]
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_fast": 1, "back_slow": 1},
        )

        greedy = capacity_aware_greedy_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )
        global_result = global_matching_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertGreaterEqual(global_result.total_realized_utility, greedy.total_realized_utility)
        self.assertEqual(global_result.capacity_violation_count, 0)
        self.assertEqual(global_result.accepted_count, 2)

    def test_min_cost_flow_matches_global_on_capacity_assignment(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_c", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.30),
            _candidate(front="front_a", back="back_slow", utility=0.29),
            _candidate(front="front_b", back="back_fast", utility=0.28),
            _candidate(front="front_b", back="back_slow", utility=0.10),
            _candidate(front="front_c", back="back_fast", utility=0.27),
            _candidate(front="front_c", back="back_slow", utility=0.26),
        ]
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_fast": 1, "back_slow": 1},
        )

        global_result = global_matching_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )
        flow_result = min_cost_flow_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertAlmostEqual(
            flow_result.total_realized_utility,
            global_result.total_realized_utility,
            places=6,
        )
        self.assertEqual(flow_result.accepted_count, global_result.accepted_count)
        self.assertEqual(flow_result.capacity_violation_count, 0)

    def test_min_cost_flow_respects_back_capacity(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_c", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.30),
            _candidate(front="front_b", back="back_fast", utility=0.28),
            _candidate(front="front_c", back="back_fast", utility=0.27),
        ]
        constraints = AssignmentConstraints(
            default_back_capacity=2,
            back_capacities={"back_fast": 2},
        )

        result = min_cost_flow_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertEqual(result.accepted_count, 2)
        self.assertEqual(result.capacity_violation_count, 0)
        self.assertLessEqual(result.max_back_load, 2)

    def test_min_cost_flow_returns_empty_when_all_utilities_non_positive(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
            FrontRequest(front_uav_id="front_b", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.00),
            _candidate(front="front_b", back="back_fast", utility=-0.01),
        ]
        constraints = AssignmentConstraints(default_back_capacity=2)

        result = min_cost_flow_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertEqual(result.selected_count, 0)
        self.assertEqual(result.accepted_count, 0)

    def test_min_cost_flow_selects_best_action_per_front_back(self) -> None:
        requests = [
            FrontRequest(front_uav_id="front_a", degradation_scenario="occlusion"),
        ]
        candidates = [
            _candidate(front="front_a", back="back_fast", utility=0.10, action_id="B3_TUNED"),
            _candidate(front="front_a", back="back_fast", utility=0.20, action_id="B2_RECALL"),
        ]
        constraints = AssignmentConstraints(default_back_capacity=1)

        result = min_cost_flow_assignment(
            scenario_id="assignment_test",
            front_requests=requests,
            candidates=candidates,
            constraints=constraints,
        )

        self.assertEqual(result.accepted_count, 1)
        self.assertEqual(result.assignments[0].action_id, "B2_RECALL")


if __name__ == "__main__":
    unittest.main()
