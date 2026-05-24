from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.communication_assignment import AssignmentConstraints  # noqa: E402
from swarm_selection.communication_selector import PairCommunicationCandidate  # noqa: E402
from swarm_selection.rolling_assignment import (  # noqa: E402
    RollingRequest,
    apply_lookahead_pressure,
    build_rolling_candidates,
    decay_back_residuals,
    estimate_back_lookahead_pressure,
    run_rolling_assignment,
)


def _candidate(
    *,
    front: str,
    back: str,
    utility: float,
    degradation: str = "occlusion",
    action_id: str = "B2_RECALL",
    latency_ms: float = 10.0,
) -> PairCommunicationCandidate:
    return PairCommunicationCandidate(
        scenario_id="rolling_test",
        degradation_scenario=degradation,
        front_uav_id=front,
        back_uav_id=back,
        action_id=action_id,
        action_name=action_id,
        trigger_collaboration=True,
        predicted_delta_quality=utility,
        delta_precision=0.0,
        precision_penalty=0.0,
        semantic_extra_latency_ms=latency_ms / 2.0,
        front_to_back_tx_ms=latency_ms / 2.0,
        front_queue_delay_ms=0.0,
        back_queue_delay_ms=0.0,
        pair_extra_latency_ms=latency_ms,
        extra_payload_bytes=1000.0,
        lambda_latency=0.001,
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


class RollingAssignmentTest(unittest.TestCase):
    def test_decay_back_residuals_floors_at_zero(self) -> None:
        residuals = decay_back_residuals(
            {"back_a": 30.0, "back_b": 5.0},
            step_ms=10.0,
        )

        self.assertEqual(residuals, {"back_a": 20.0, "back_b": 0.0})

    def test_build_rolling_candidates_adds_wait_and_residual_latency(self) -> None:
        base = _candidate(front="front_a", back="back_a", utility=0.1, latency_ms=10.0)
        request = RollingRequest(
            request_id="req_1",
            front_uav_id="front_a",
            degradation_scenario="occlusion",
            arrival_step=0,
            arrival_time_ms=0.0,
        )

        candidates = build_rolling_candidates(
            pending_requests=[request],
            base_candidates_by_key={("front_a", "occlusion"): [base]},
            back_residual_ms={"back_a": 20.0},
            now_ms=50.0,
            reset_back_residual=False,
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].front_uav_id, "req_1")
        self.assertAlmostEqual(candidates[0].pair_extra_latency_ms, 80.0)
        self.assertAlmostEqual(candidates[0].utility, 0.02)

    def test_reset_mode_ignores_back_residual(self) -> None:
        base = _candidate(front="front_a", back="back_a", utility=0.1, latency_ms=10.0)
        request = RollingRequest(
            request_id="req_1",
            front_uav_id="front_a",
            degradation_scenario="occlusion",
            arrival_step=0,
            arrival_time_ms=0.0,
        )

        candidates = build_rolling_candidates(
            pending_requests=[request],
            base_candidates_by_key={("front_a", "occlusion"): [base]},
            back_residual_ms={"back_a": 20.0},
            now_ms=50.0,
            reset_back_residual=True,
        )

        self.assertAlmostEqual(candidates[0].pair_extra_latency_ms, 60.0)
        self.assertAlmostEqual(candidates[0].utility, 0.04)

    def test_lookahead_pressure_penalizes_future_back_opportunity(self) -> None:
        current = _candidate(front="req_1", back="back_a", utility=0.10)
        future = _candidate(front="front_a", back="back_a", utility=0.20, degradation="mixed")

        pressure = estimate_back_lookahead_pressure(
            step=0,
            front_ids=["front_a"],
            degradation_pattern=["occlusion", "mixed"],
            base_candidates_by_key={("front_a", "mixed"): [future]},
            lookahead_steps=1,
        )
        adjusted = apply_lookahead_pressure(
            candidates=[current],
            back_pressure=pressure,
            pressure_weight=0.5,
        )

        self.assertAlmostEqual(pressure["back_a"], 0.20)
        self.assertAlmostEqual(adjusted[0].utility, 0.0)
        self.assertFalse(adjusted[0].trigger_collaboration)

    def test_rolling_run_accepts_and_carries_residual(self) -> None:
        candidates = {
            ("front_a", "occlusion"): [
                _candidate(front="front_a", back="back_a", utility=0.1, latency_ms=10.0)
            ],
            ("front_b", "mixed"): [
                _candidate(front="front_b", back="back_a", utility=0.1, degradation="mixed", latency_ms=10.0)
            ],
        }
        constraints = AssignmentConstraints(
            default_back_capacity=2,
            back_capacities={"back_a": 2},
            deadline_ms=200.0,
        )

        result = run_rolling_assignment(
            algorithm="rolling_min_cost_flow",
            run_id="rolling_test",
            front_ids=["front_a", "front_b"],
            back_ids=["back_a"],
            degradation_pattern=["occlusion", "mixed"],
            base_candidates_by_key=candidates,
            constraints=constraints,
            steps=1,
            step_ms=50.0,
            arrival_prob=1.0,
            seed=1,
        )

        self.assertEqual(result.generated_count, 2)
        self.assertEqual(result.accepted_count, 2)
        self.assertEqual(result.expired_count, 0)
        self.assertAlmostEqual(result.max_back_residual_ms, 20.0)

    def test_pending_request_expires_when_no_candidate_available(self) -> None:
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_a": 1},
            deadline_ms=0.0,
        )

        result = run_rolling_assignment(
            algorithm="rolling_min_cost_flow",
            run_id="rolling_test",
            front_ids=["front_a"],
            back_ids=["back_a"],
            degradation_pattern=["occlusion"],
            base_candidates_by_key={},
            constraints=constraints,
            steps=2,
            step_ms=50.0,
            arrival_prob=1.0,
            seed=1,
        )

        self.assertEqual(result.generated_count, 2)
        self.assertEqual(result.accepted_count, 0)
        self.assertEqual(result.expired_count, 1)
        self.assertEqual(result.pending_count, 1)

    def test_lookahead_algorithm_runs_with_same_accounting(self) -> None:
        candidates = {
            ("front_a", "occlusion"): [
                _candidate(front="front_a", back="back_a", utility=0.1, latency_ms=10.0)
            ],
        }
        constraints = AssignmentConstraints(
            default_back_capacity=1,
            back_capacities={"back_a": 1},
            deadline_ms=100.0,
        )

        result = run_rolling_assignment(
            algorithm="rolling_lookahead_min_cost_flow",
            run_id="rolling_test",
            front_ids=["front_a"],
            back_ids=["back_a"],
            degradation_pattern=["occlusion"],
            base_candidates_by_key=candidates,
            constraints=constraints,
            steps=1,
            step_ms=10.0,
            arrival_prob=1.0,
            seed=1,
            lookahead_steps=2,
            lookahead_pressure_weight=0.0,
        )

        self.assertEqual(result.generated_count, 1)
        self.assertEqual(result.accepted_count, 1)
        self.assertEqual(result.algorithm, "rolling_lookahead_min_cost_flow")


if __name__ == "__main__":
    unittest.main()
