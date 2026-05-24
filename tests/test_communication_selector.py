from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection.communication_selector import (  # noqa: E402
    ActionGuard,
    CommunicationCostQualityRecord,
    QualityWeights,
    build_records_from_delta_rows,
    decide_collaboration,
    evaluate_pair_communication_candidates,
    precision_penalty_for_record,
    predict_delta_quality,
    select_pair_communication_action,
    utility_for_record,
)
from swarm_selection.link_models import LinkModelConfig  # noqa: E402
from swarm_selection.performance_bank import PerformanceBank, PerformanceRecord  # noqa: E402
from swarm_selection.scenario import EdgeSpec, FleetScenario, TaskSpec, UavSpec  # noqa: E402


def _perf_record(*, device_id: str, action_id: str, e2e_ms: float) -> PerformanceRecord:
    return PerformanceRecord(
        sender_device_id=device_id,
        network_profile="good",
        sender_load_profile="idle",
        sender_load_kind="none",
        receiver_load_profile="idle",
        receiver_load_kind="none",
        action_id=action_id,
        action_name=f"action_{action_id}",
        e2e_mean_ms=e2e_ms,
        e2e_p95_ms=e2e_ms,
        completed_ok_rate=1.0,
        strict_pass_rate=1.0,
        preprocess_mean_ms_sender=0.0,
        prefix_mean_ms_sender=0.0,
        encode_mean_ms_sender=0.0,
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


class CommunicationSelectorTest(unittest.TestCase):
    def test_predict_delta_quality_uses_weights(self) -> None:
        value = predict_delta_quality(
            delta_f1=0.10,
            delta_precision=-0.10,
            delta_recall=0.20,
            delta_small_recall=0.40,
            weights=QualityWeights(f1=0.5, precision=0.5, recall=0.25, small_recall=0.25),
        )

        self.assertAlmostEqual(value, 0.15)

    def test_decision_triggers_only_positive_incremental_utility(self) -> None:
        record = CommunicationCostQualityRecord(
            scenario="occlusion",
            action_id="B3_TUNED",
            action_name="proposal_rich_backend_augment_tuned",
            delta_f1=0.03,
            delta_recall=0.05,
            delta_small_recall=0.05,
            extra_latency_ms=10.0,
            extra_payload_bytes=1000.0,
            predicted_delta_quality=0.03,
        )

        utility = utility_for_record(record, lambda_latency=0.001, lambda_payload=0.000001)
        decision = decide_collaboration(record, lambda_latency=0.001, lambda_payload=0.000001)

        self.assertAlmostEqual(utility, 0.019)
        self.assertTrue(decision.trigger_collaboration)
        self.assertEqual(decision.action_id, "B3_TUNED")

    def test_precision_penalty_reduces_utility_for_precision_drop(self) -> None:
        record = CommunicationCostQualityRecord(
            scenario="occlusion",
            action_id="B2_RECALL",
            action_name="proposal_rich_backend_review_recall_first",
            delta_f1=-0.01,
            delta_recall=0.09,
            delta_small_recall=0.09,
            extra_latency_ms=10.0,
            extra_payload_bytes=1000.0,
            predicted_delta_quality=0.09,
            delta_precision=-0.10,
        )

        penalty = precision_penalty_for_record(record, precision_penalty_weight=0.5)
        utility = utility_for_record(
            record,
            lambda_latency=0.001,
            lambda_payload=0.000001,
            precision_penalty_weight=0.5,
        )

        self.assertAlmostEqual(penalty, 0.05)
        self.assertAlmostEqual(utility, 0.029)

    def test_decision_falls_back_to_none_when_cost_exceeds_gain(self) -> None:
        record = CommunicationCostQualityRecord(
            scenario="fog",
            action_id="B3_TUNED",
            action_name="proposal_rich_backend_augment_tuned",
            delta_f1=0.0,
            delta_recall=0.0,
            delta_small_recall=0.0,
            extra_latency_ms=3.0,
            extra_payload_bytes=250.0,
            predicted_delta_quality=0.0,
        )

        decision = decide_collaboration(record, lambda_latency=0.001, lambda_payload=0.000001)

        self.assertFalse(decision.trigger_collaboration)
        self.assertEqual(decision.action_id, "none")
        self.assertEqual(decision.reason, "cost_exceeds_predicted_gain")

    def test_build_records_promotes_source_b3_to_tuned_action(self) -> None:
        rows = [
            {
                "scenario": "clean",
                "action_id": "B1",
                "delta_f1_vs_b0": "0.0",
                "delta_recall_vs_b0": "0.0",
                "delta_small_recall_vs_b0": "0.0",
                "delta_latency_ms_vs_b0": "1.0",
                "delta_payload_bytes_vs_b0": "100.0",
            },
            {
                "scenario": "clean",
                "action_id": "B3",
                "delta_f1_vs_b0": "0.01",
                "delta_recall_vs_b0": "0.02",
                "delta_small_recall_vs_b0": "0.03",
                "delta_latency_ms_vs_b0": "12.0",
                "delta_payload_bytes_vs_b0": "4000.0",
            },
        ]

        records = build_records_from_delta_rows(
            rows,
            source_action_id="B3",
            output_action_id="B3_TUNED",
            output_action_name="proposal_rich_backend_augment_tuned",
            quality_weights=QualityWeights(f1=1.0),
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].action_id, "B3_TUNED")
        self.assertAlmostEqual(records[0].delta_f1, 0.01)
        self.assertAlmostEqual(records[0].delta_precision, 0.0)
        self.assertAlmostEqual(records[0].predicted_delta_quality, 0.01)

    def test_pair_selector_uses_back_queue_delay(self) -> None:
        scenario = FleetScenario(
            scenario_id="pair_queue_test",
            description="",
            edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
            task=TaskSpec(task_id="task", position_m=(0.0, 0.0), service_radius_m=1000.0),
            link_model=LinkModelConfig(),
            uavs=(
                UavSpec(
                    uav_id="front",
                    sender_device_id="front_device",
                    position_m=(0.0, 0.0),
                    occupancy_state=0,
                    available_actions=(),
                ),
                UavSpec(
                    uav_id="near_busy_back",
                    sender_device_id="busy_back_device",
                    position_m=(10.0, 0.0),
                    occupancy_state=1,
                    available_actions=(),
                ),
                UavSpec(
                    uav_id="far_idle_back",
                    sender_device_id="idle_back_device",
                    position_m=(200.0, 0.0),
                    occupancy_state=0,
                    available_actions=(),
                ),
            ),
        )
        bank = PerformanceBank(
            [
                _perf_record(device_id="busy_back_device", action_id="A0", e2e_ms=100.0),
            ]
        )
        communication_records = [
            CommunicationCostQualityRecord(
                scenario="occlusion",
                action_id="B3_TUNED",
                action_name="proposal_rich_backend_augment_tuned",
                delta_f1=0.05,
                delta_recall=0.05,
                delta_small_recall=0.05,
                extra_latency_ms=5.0,
                extra_payload_bytes=1000.0,
                predicted_delta_quality=0.05,
            )
        ]

        candidates = evaluate_pair_communication_candidates(
            scenario=scenario,
            performance_bank=bank,
            communication_records=communication_records,
            degradation_scenario="occlusion",
            lambda_latency=0.001,
            lambda_payload=0.000001,
            pair_mode="all_directed",
            front_uav_id="front",
        )
        selection = select_pair_communication_action(
            scenario_id=scenario.scenario_id,
            degradation_scenario="occlusion",
            candidates=candidates,
        )

        self.assertEqual(len(candidates), 2)
        self.assertEqual(selection.selected_action_id, "B3_TUNED")
        self.assertEqual(selection.selected_back_uav_id, "far_idle_back")
        busy = next(item for item in candidates if item.back_uav_id == "near_busy_back")
        idle = next(item for item in candidates if item.back_uav_id == "far_idle_back")
        self.assertGreater(busy.back_queue_delay_ms, idle.back_queue_delay_ms)
        self.assertGreater(idle.utility, busy.utility)

    def test_pair_selector_falls_back_when_degradation_gain_is_zero(self) -> None:
        scenario = FleetScenario(
            scenario_id="pair_fog_test",
            description="",
            edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
            task=TaskSpec(task_id="task", position_m=(0.0, 0.0), service_radius_m=1000.0),
            link_model=LinkModelConfig(),
            uavs=(
                UavSpec(uav_id="front", sender_device_id="front_device", position_m=(0.0, 0.0), available_actions=()),
                UavSpec(uav_id="back", sender_device_id="back_device", position_m=(10.0, 0.0), available_actions=()),
            ),
        )
        communication_records = [
            CommunicationCostQualityRecord(
                scenario="fog",
                action_id="B3_TUNED",
                action_name="proposal_rich_backend_augment_tuned",
                delta_f1=0.0,
                delta_recall=0.0,
                delta_small_recall=0.0,
                extra_latency_ms=3.0,
                extra_payload_bytes=250.0,
                predicted_delta_quality=0.0,
            )
        ]

        candidates = evaluate_pair_communication_candidates(
            scenario=scenario,
            performance_bank=PerformanceBank([]),
            communication_records=communication_records,
            degradation_scenario="fog",
            lambda_latency=0.001,
            lambda_payload=0.000001,
            pair_mode="all_directed",
            front_uav_id="front",
        )
        selection = select_pair_communication_action(
            scenario_id=scenario.scenario_id,
            degradation_scenario="fog",
            candidates=candidates,
        )

        self.assertEqual(selection.selected_action_id, "none")
        self.assertEqual(selection.selected_back_uav_id, "none")

    def test_action_specific_guard_can_veto_b2_and_allow_b3(self) -> None:
        scenario = FleetScenario(
            scenario_id="action_guard_test",
            description="",
            edge=EdgeSpec(edge_id="edge", position_m=(0.0, 0.0)),
            task=TaskSpec(task_id="task", position_m=(0.0, 0.0), service_radius_m=1000.0),
            link_model=LinkModelConfig(),
            uavs=(
                UavSpec(uav_id="front", sender_device_id="front_device", position_m=(0.0, 0.0), available_actions=()),
                UavSpec(uav_id="back", sender_device_id="back_device", position_m=(10.0, 0.0), available_actions=()),
            ),
        )
        communication_records = [
            CommunicationCostQualityRecord(
                scenario="mixed",
                action_id="B2_RECALL",
                action_name="proposal_rich_backend_review_recall_first",
                delta_f1=-0.01,
                delta_precision=-0.20,
                delta_recall=0.10,
                delta_small_recall=0.10,
                extra_latency_ms=1.0,
                extra_payload_bytes=100.0,
                predicted_delta_quality=0.10,
            ),
            CommunicationCostQualityRecord(
                scenario="mixed",
                action_id="B3_TUNED",
                action_name="proposal_rich_backend_augment_tuned",
                delta_f1=0.03,
                delta_precision=-0.02,
                delta_recall=0.03,
                delta_small_recall=0.03,
                extra_latency_ms=1.0,
                extra_payload_bytes=100.0,
                predicted_delta_quality=0.03,
            ),
        ]

        candidates = []
        for action_id in ("B2_RECALL", "B3_TUNED"):
            candidates.extend(
                evaluate_pair_communication_candidates(
                    scenario=scenario,
                    performance_bank=PerformanceBank([]),
                    communication_records=communication_records,
                    degradation_scenario="mixed",
                    action_id=action_id,
                    lambda_latency=0.0,
                    lambda_payload=0.0,
                    action_guards={
                        "B2_RECALL": ActionGuard(min_delta_precision=-0.10),
                    },
                    pair_mode="all_directed",
                    front_uav_id="front",
                )
            )
        selection = select_pair_communication_action(
            scenario_id=scenario.scenario_id,
            degradation_scenario="mixed",
            candidates=candidates,
        )

        self.assertEqual(selection.selected_action_id, "B3_TUNED")
        b2_candidate = next(item for item in candidates if item.action_id == "B2_RECALL")
        self.assertFalse(b2_candidate.feasible)
        self.assertIn("action_guard_delta_precision_failed", b2_candidate.fail_reason)


if __name__ == "__main__":
    unittest.main()
