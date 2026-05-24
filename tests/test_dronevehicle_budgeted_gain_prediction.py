from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_dronevehicle_budgeted_gain_prediction.py"

spec = importlib.util.spec_from_file_location("run_dronevehicle_budgeted_gain_prediction", SCRIPT_PATH)
assert spec is not None
budgeted = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = budgeted
assert spec.loader is not None
spec.loader.exec_module(budgeted)


class DroneVehicleBudgetedGainPredictionTest(unittest.TestCase):
    def _sample(
        self,
        image_name: str,
        *,
        value: float,
        b2_utility: float,
        b3_utility: float = 0.0,
    ) -> budgeted.Sample:
        oracle_action, oracle_utility = budgeted._oracle_action(
            b2_utility,
            b3_utility,
            min_utility=0.0,
        )
        return budgeted.Sample(
            image_name=image_name,
            features={
                "b0_num_det": value,
                "b1_num_det": value + 1.0,
                "proposal_extra_count": 1.0,
                "img_laplacian_log": value * 0.1,
                "img_haze_proxy": value * 0.2,
                "latent_l15_global_mean": value * 0.3,
            },
            utility_by_action={
                budgeted.ACTION_NONE: 0.0,
                budgeted.ACTION_B2: b2_utility,
                budgeted.ACTION_B3: b3_utility,
            },
            oracle_action=oracle_action,
            oracle_utility=oracle_utility,
            label_fields={},
        )

    def test_select_from_scores_abstains_below_threshold(self) -> None:
        self.assertEqual(
            budgeted.select_from_scores(
                {budgeted.ACTION_B2: 0.03, budgeted.ACTION_B3: 0.02},
                threshold=0.05,
            ),
            budgeted.ACTION_NONE,
        )
        self.assertEqual(
            budgeted.select_from_scores(
                {budgeted.ACTION_B2: 0.03, budgeted.ACTION_B3: 0.07},
                threshold=0.05,
            ),
            budgeted.ACTION_B3,
        )

    def test_ridge_regressor_predicts_action_utilities(self) -> None:
        samples = [
            self._sample("a.jpg", value=0.0, b2_utility=0.0, b3_utility=0.0),
            self._sample("b.jpg", value=1.0, b2_utility=1.0, b3_utility=-1.0),
            self._sample("c.jpg", value=2.0, b2_utility=2.0, b3_utility=-2.0),
            self._sample("d.jpg", value=3.0, b2_utility=3.0, b3_utility=-3.0),
        ]
        model = budgeted.train_ridge(samples, feature_names=["b0_num_det"], alpha=1e-6)

        prediction = budgeted.predict_ridge(
            model,
            self._sample("z.jpg", value=4.0, b2_utility=0.0, b3_utility=0.0),
        )

        self.assertGreater(prediction[budgeted.ACTION_B2], 3.5)
        self.assertLess(prediction[budgeted.ACTION_B3], -3.5)

    def test_budget_threshold_selection_respects_trigger_budget(self) -> None:
        samples = [
            self._sample("a.jpg", value=1.0, b2_utility=1.0),
            self._sample("b.jpg", value=1.0, b2_utility=1.0),
            self._sample("c.jpg", value=1.0, b2_utility=-1.0),
            self._sample("d.jpg", value=1.0, b2_utility=-1.0),
        ]
        predictions = {
            "a.jpg": {budgeted.ACTION_B2: 0.9, budgeted.ACTION_B3: 0.0},
            "b.jpg": {budgeted.ACTION_B2: 0.8, budgeted.ACTION_B3: 0.0},
            "c.jpg": {budgeted.ACTION_B2: 0.2, budgeted.ACTION_B3: 0.0},
            "d.jpg": {budgeted.ACTION_B2: 0.1, budgeted.ACTION_B3: 0.0},
        }

        threshold, score, trigger = budgeted.select_budget_threshold(
            samples,
            predictions,
            budget=0.5,
        )

        self.assertLessEqual(trigger, 0.5)
        self.assertEqual(score, 0.5)
        selected = [
            budgeted.select_from_scores(predictions[sample.image_name], threshold=threshold)
            for sample in samples
        ]
        self.assertEqual(selected.count(budgeted.ACTION_B2), 2)

    def test_feature_groups_are_separated(self) -> None:
        sample = self._sample("a.jpg", value=1.0, b2_utility=1.0)
        samples = [
            self._sample("a.jpg", value=1.0, b2_utility=1.0),
            self._sample("b.jpg", value=2.0, b2_utility=2.0),
        ]

        detection = budgeted.feature_names_for_group([sample], "D")
        visual = budgeted.feature_names_for_group([sample], "V")
        hybrid = budgeted.feature_names_for_group([sample], "H")
        compact = budgeted.feature_names_for_group(samples, "HC", latent_top_k=1, latent_selection_samples=samples)

        self.assertIn("b0_num_det", detection)
        self.assertNotIn("img_laplacian_log", detection)
        self.assertNotIn("latent_l15_global_mean", detection)
        self.assertEqual(visual, ["img_haze_proxy", "img_laplacian_log"])
        self.assertIn("b0_num_det", hybrid)
        self.assertIn("img_laplacian_log", hybrid)
        self.assertIn("latent_l15_global_mean", hybrid)
        self.assertIn("b0_num_det", compact)
        self.assertIn("img_laplacian_log", compact)
        self.assertEqual(sum(1 for name in compact if name.startswith("latent_")), 1)

    def test_detection_features_include_score_distribution_and_grid_density(self) -> None:
        row = {
            "img_w": "100",
            "img_h": "100",
            "transmission_payload_bytes": "123",
            "e2e_total_ms": "4.5",
            "candidate_detections_json": json.dumps(
                {
                    "boxes_xyxy": [
                        [0, 0, 10, 10],
                        [25, 0, 35, 10],
                        [0, 25, 10, 35],
                        [75, 75, 95, 95],
                    ],
                    "scores": [0.05, 0.20, 0.40, 0.90],
                    "classes": [3, 3, 3, 3],
                }
            ),
        }

        features = budgeted._detection_features(
            prefix="b1",
            row=row,
            pred_class_ids={3},
            score_thres=0.25,
            small_area_ratio=0.02,
        )

        self.assertAlmostEqual(features["b1_score_q50"], 0.30)
        self.assertEqual(features["b1_score_band_000_010_count"], 1.0)
        self.assertEqual(features["b1_score_band_010_025_count"], 1.0)
        self.assertEqual(features["b1_score_band_075_100_count"], 1.0)
        self.assertEqual(features["b1_small_pred_count"], 3.0)
        self.assertGreaterEqual(features["b1_grid_occupied_cells"], 3.0)
        self.assertGreater(features["b1_grid_entropy"], 0.0)

    def test_false_trigger_constrained_threshold_rejects_bad_triggers(self) -> None:
        samples = [
            self._sample("a.jpg", value=1.0, b2_utility=1.0),
            self._sample("b.jpg", value=1.0, b2_utility=1.0),
            self._sample("c.jpg", value=1.0, b2_utility=-1.0),
            self._sample("d.jpg", value=1.0, b2_utility=-1.0),
        ]
        predictions = {
            "a.jpg": {budgeted.ACTION_B2: 0.9, budgeted.ACTION_B3: 0.0},
            "b.jpg": {budgeted.ACTION_B2: 0.8, budgeted.ACTION_B3: 0.0},
            "c.jpg": {budgeted.ACTION_B2: 0.7, budgeted.ACTION_B3: 0.0},
            "d.jpg": {budgeted.ACTION_B2: 0.6, budgeted.ACTION_B3: 0.0},
        }

        selection = budgeted.select_false_trigger_constrained_threshold(
            samples,
            predictions,
            budget=1.0,
            max_false_trigger_rate=0.0,
        )

        self.assertTrue(selection.constraint_satisfied)
        self.assertFalse(selection.constraint_fallback)
        self.assertEqual(selection.validation_mean_utility, 0.5)
        self.assertEqual(selection.validation_false_trigger_rate, 0.0)
        selected = [
            budgeted.select_from_scores(predictions[sample.image_name], threshold=selection.threshold)
            for sample in samples
        ]
        self.assertEqual(selected.count(budgeted.ACTION_B2), 2)

    def test_false_trigger_constraint_falls_back_when_impossible(self) -> None:
        sample = self._sample("a.jpg", value=1.0, b2_utility=1.0)

        selection = budgeted.select_false_trigger_constrained_threshold(
            [sample],
            {"a.jpg": {budgeted.ACTION_B2: 1.0, budgeted.ACTION_B3: 0.0}},
            budget=1.0,
            max_false_trigger_rate=-0.1,
        )

        self.assertFalse(selection.constraint_satisfied)
        self.assertTrue(selection.constraint_fallback)

    def test_hard_topk_policy_never_exceeds_budget(self) -> None:
        samples = [
            self._sample("a.jpg", value=1.0, b2_utility=1.0),
            self._sample("b.jpg", value=1.0, b2_utility=1.0),
            self._sample("c.jpg", value=1.0, b2_utility=1.0),
            self._sample("d.jpg", value=1.0, b2_utility=1.0),
        ]
        predictions = {
            "a.jpg": {budgeted.ACTION_B2: 0.9, budgeted.ACTION_B3: 0.0},
            "b.jpg": {budgeted.ACTION_B2: 0.8, budgeted.ACTION_B3: 0.0},
            "c.jpg": {budgeted.ACTION_B2: 0.7, budgeted.ACTION_B3: 0.0},
            "d.jpg": {budgeted.ACTION_B2: 0.6, budgeted.ACTION_B3: 0.0},
        }

        rows = budgeted.hard_topk_policy_rows(
            samples,
            predictions=predictions,
            policy_id="ridge_D_hard_topk",
            fraction=0.2,
            seed=11,
            budget=0.5,
            feature_group="D",
        )

        triggered = [row for row in rows if row["selected_action"] != budgeted.ACTION_NONE]
        self.assertEqual(len(triggered), 2)
        self.assertEqual({row["image_name"] for row in triggered}, {"a.jpg", "b.jpg"})

    def test_oracle_top_budget_respects_budget(self) -> None:
        samples = [
            self._sample("a.jpg", value=1.0, b2_utility=4.0),
            self._sample("b.jpg", value=1.0, b2_utility=3.0),
            self._sample("c.jpg", value=1.0, b2_utility=2.0),
            self._sample("d.jpg", value=1.0, b2_utility=-1.0),
        ]

        rows = budgeted.oracle_top_budget_rows(
            samples,
            fraction=0.2,
            seed=11,
            budget=0.5,
            feature_group="oracle",
        )

        triggered = [row for row in rows if row["selected_action"] != budgeted.ACTION_NONE]
        self.assertEqual(len(triggered), 2)
        self.assertEqual(sum(float(row["selected_true_utility"]) for row in rows), 7.0)


if __name__ == "__main__":
    unittest.main()
