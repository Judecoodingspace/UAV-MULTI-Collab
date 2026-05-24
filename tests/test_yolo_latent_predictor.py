from __future__ import annotations

import importlib.util
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_image_level_gain_prediction.py"

spec = importlib.util.spec_from_file_location("run_image_level_gain_prediction", SCRIPT_PATH)
assert spec is not None
predictor = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = predictor
assert spec.loader is not None
spec.loader.exec_module(predictor)


class YoloLatentPredictorTest(unittest.TestCase):
    def _sample(self, image_name: str, split: str = "") -> predictor.Sample:
        return predictor.Sample(
            scenario="clean",
            image_name=image_name,
            split=split,
            features={
                "img_laplacian_log": 4.0,
                "img_contrast_p95_p05": 0.5,
                "img_haze_proxy": 1.0,
            },
            utility_by_action={
                predictor.ACTION_NONE: 0.0,
                predictor.ACTION_B2: 0.1,
                predictor.ACTION_B3: -0.1,
            },
            oracle_action=predictor.ACTION_B2,
            oracle_utility=0.1,
            label_fields={},
        )

    def test_latent_features_from_tensor_are_finite_and_named(self) -> None:
        tensor = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(1, 2, 3, 4)

        features = predictor._latent_features_from_tensor(15, tensor)

        self.assertIn("latent_l15_global_mean", features)
        self.assertIn("latent_l15_c000_mean", features)
        self.assertIn("latent_l15_c001_std", features)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)).item() for value in features.values()))

    def test_cache_layer_check_requires_each_layer_prefix(self) -> None:
        features = {
            "latent_l15_global_mean": 1.0,
            "latent_l18_global_mean": 2.0,
        }

        self.assertTrue(predictor._cache_has_latent_layers(features, [15, 18]))
        self.assertFalse(predictor._cache_has_latent_layers(features, [15, 18, 21]))

    def test_b2_guard_downgrades_to_b3_when_guard_rejects_b2(self) -> None:
        selected = predictor._select_with_b2_action_guard(
            {
                predictor.ACTION_B2: 0.10,
                predictor.ACTION_B3: 0.03,
            },
            {
                predictor.ACTION_B2: -0.01,
                predictor.ACTION_B3: -0.01,
            },
            visual_threshold=0.0,
            learned_threshold=0.0,
            downgrade_threshold=0.0,
            mode="downgrade",
        )

        self.assertEqual(selected, predictor.ACTION_B3)

    def test_b2_scalar_guard_only_downgrades_high_risk_b2(self) -> None:
        selected = predictor._select_with_b2_scalar_guard(
            {
                predictor.ACTION_B2: 0.10,
                predictor.ACTION_B3: 0.03,
            },
            risk=0.9,
            risk_threshold=0.5,
            base_threshold=0.0,
            downgrade_threshold=0.0,
            mode="downgrade",
        )

        self.assertEqual(selected, predictor.ACTION_B3)

        unguarded = predictor._select_with_b2_scalar_guard(
            {
                predictor.ACTION_B2: 0.10,
                predictor.ACTION_B3: 0.03,
            },
            risk=0.1,
            risk_threshold=0.5,
            base_threshold=0.0,
            downgrade_threshold=0.0,
            mode="downgrade",
        )

        self.assertEqual(unguarded, predictor.ACTION_B2)

    def test_b2_only_selector_ignores_high_b3_score(self) -> None:
        selected = predictor._select_b2_from_scores(
            {
                predictor.ACTION_B2: 0.05,
                predictor.ACTION_B3: 0.90,
            },
            threshold=0.01,
        )

        self.assertEqual(selected, predictor.ACTION_B2)

        abstained = predictor._select_b2_from_scores(
            {
                predictor.ACTION_B2: 0.005,
                predictor.ACTION_B3: 0.90,
            },
            threshold=0.01,
        )

        self.assertEqual(abstained, predictor.ACTION_NONE)

    def test_b2_threshold_selection_optimizes_b2_vs_none_only(self) -> None:
        samples = [
            predictor.Sample(
                scenario="clean",
                image_name="gain.jpg",
                split="validation",
                features={"score": 0.9},
                utility_by_action={
                    predictor.ACTION_NONE: 0.0,
                    predictor.ACTION_B2: 1.0,
                    predictor.ACTION_B3: 10.0,
                },
                oracle_action=predictor.ACTION_B3,
                oracle_utility=10.0,
                label_fields={},
            ),
            predictor.Sample(
                scenario="clean",
                image_name="nogain.jpg",
                split="validation",
                features={"score": 0.1},
                utility_by_action={
                    predictor.ACTION_NONE: 0.0,
                    predictor.ACTION_B2: -1.0,
                    predictor.ACTION_B3: 10.0,
                },
                oracle_action=predictor.ACTION_B3,
                oracle_utility=10.0,
                label_fields={},
            ),
        ]

        threshold, score, trigger_rate = predictor._select_b2_utility_threshold(
            validation_samples=samples,
            predict_scores=lambda sample: {
                predictor.ACTION_B2: float(sample.features["score"]),
                predictor.ACTION_B3: 100.0,
            },
            threshold_grid=[0.0, 0.5],
            fallback_threshold=0.0,
        )

        self.assertEqual(threshold, 0.5)
        self.assertEqual(score, 0.5)
        self.assertEqual(trigger_rate, 0.5)

    def test_hybrid_feature_builders_include_visual_and_latent(self) -> None:
        sample = predictor.Sample(
            scenario="clean",
            image_name="frame.jpg",
            split="train",
            features={
                "img_laplacian_log": 4.0,
                "b0_score_mean": 0.6,
                "latent_l15_global_mean": 0.2,
                "learned_scenario_prob=blur_heavy": 0.1,
                "est_scenario_distance_min": 0.3,
            },
            utility_by_action={
                predictor.ACTION_B2: 0.1,
                predictor.ACTION_B3: 0.0,
            },
            oracle_action=predictor.ACTION_B2,
            oracle_utility=0.1,
            label_fields={},
        )

        hybrid = predictor._hybrid_feature_names([sample])
        hybrid_state = predictor._hybrid_state_feature_names([sample])
        visual_augmented = predictor._visual_augmented_feature_names([sample])

        self.assertIn("img_laplacian_log", hybrid)
        self.assertIn("b0_score_mean", hybrid)
        self.assertIn("latent_l15_global_mean", hybrid)
        self.assertNotIn("learned_scenario_prob=blur_heavy", hybrid)
        self.assertIn("learned_scenario_prob=blur_heavy", hybrid_state)
        self.assertIn("latent_l15_global_mean", hybrid_state)
        self.assertNotIn("est_scenario_distance_min", hybrid_state)
        self.assertIn("learned_scenario_prob=blur_heavy", visual_augmented)
        self.assertNotIn("latent_l15_global_mean", visual_augmented)

    def test_action_selection_abstains_when_confidence_is_low(self) -> None:
        selected = predictor._select_from_action_probabilities(
            {
                predictor.ACTION_NONE: 0.20,
                predictor.ACTION_B2: 0.45,
                predictor.ACTION_B3: 0.35,
            },
            min_confidence=0.50,
        )

        self.assertEqual(selected, predictor.ACTION_NONE)

    def test_action_probability_scalar_guard_raises_confidence_for_high_risk(self) -> None:
        selected = predictor._select_from_action_probabilities_with_scalar_guard(
            {
                predictor.ACTION_NONE: 0.10,
                predictor.ACTION_B2: 0.55,
                predictor.ACTION_B3: 0.35,
            },
            risk=0.9,
            risk_threshold=0.5,
            base_confidence=0.0,
            guard_confidence=0.8,
        )

        self.assertEqual(selected, predictor.ACTION_NONE)

    def test_action_probability_safe_ridge_guard_vetoes_when_safe_policy_abstains(self) -> None:
        selected = predictor._select_with_action_probability_safe_ridge_guard(
            {
                predictor.ACTION_NONE: 0.10,
                predictor.ACTION_B2: 0.55,
                predictor.ACTION_B3: 0.35,
            },
            predictor.ACTION_NONE,
            base_confidence=0.0,
            mode="veto",
        )

        self.assertEqual(selected, predictor.ACTION_NONE)

    def test_action_probability_safe_ridge_guard_downgrades_b2_to_b3(self) -> None:
        selected = predictor._select_with_action_probability_safe_ridge_guard(
            {
                predictor.ACTION_NONE: 0.10,
                predictor.ACTION_B2: 0.55,
                predictor.ACTION_B3: 0.35,
            },
            predictor.ACTION_B3,
            base_confidence=0.0,
            mode="b2_downgrade",
        )

        self.assertEqual(selected, predictor.ACTION_B3)

    def test_parse_detection_payload_accepts_multiple_vehicle_classes(self) -> None:
        payload = json.dumps(
            {
                "boxes_xyxy": [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
                "scores": [0.9, 0.8, 0.7],
                "classes": [3, 5, 0],
            }
        )

        parsed = predictor._parse_detection_payload(payload, pred_class_ids={3, 5, 8})

        self.assertEqual(len(parsed), 2)
        self.assertEqual([item.class_id for item in parsed], [3, 5])

    def test_load_action_rows_normalizes_tuned_action_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "root" / "clean"
            path.mkdir(parents=True)
            with (path / "backend_review_detail.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["image_name", "action_id", "candidate_detections_json"])
                writer.writeheader()
                writer.writerow({"image_name": "00001.jpg", "action_id": "B2_RECALL", "candidate_detections_json": "{}"})
                writer.writerow({"image_name": "00001.jpg", "action_id": "B3_TUNED", "candidate_detections_json": "{}"})

            rows = predictor._load_action_rows(Path(tmp) / "root", "clean")

            self.assertIn(("00001.jpg", predictor.ACTION_B2), rows)
            self.assertIn(("00001.jpg", predictor.ACTION_B3), rows)

    def test_load_action_rows_accepts_flat_backend_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "root"
            path.mkdir(parents=True)
            with (path / "backend_review_detail.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["image_name", "action_id", "candidate_detections_json"])
                writer.writeheader()
                writer.writerow({"image_name": "00001.jpg", "action_id": "B2", "candidate_detections_json": "{}"})
                writer.writerow({"image_name": "00001.jpg", "action_id": "B3", "candidate_detections_json": "{}"})

            rows = predictor._load_action_rows(Path(tmp) / "root", "clean")

            self.assertIn(("00001.jpg", predictor.ACTION_B2), rows)
            self.assertIn(("00001.jpg", predictor.ACTION_B3), rows)

    def test_transfer_source_split_has_train_and_validation_only(self) -> None:
        samples = [self._sample(f"{idx:05d}.jpg") for idx in range(10)]

        split = predictor._assign_train_validation(samples, validation_fraction=0.2, seed=1)

        split_values = {sample.split for sample in split}
        self.assertEqual(split_values, {"train", "validation"})
        self.assertGreater(sum(sample.split == "train" for sample in split), 0)
        self.assertGreater(sum(sample.split == "validation" for sample in split), 0)

    def test_transfer_target_split_without_calibration_is_all_test(self) -> None:
        samples = [self._sample(f"{idx:05d}.jpg") for idx in range(10)]

        split = predictor._assign_transfer_target_splits(samples, calibration_fraction=0.0, seed=1)

        self.assertEqual({sample.split for sample in split}, {"test"})

    def test_transfer_target_calibration_split_has_validation_and_test(self) -> None:
        samples = [self._sample(f"{idx:05d}.jpg") for idx in range(10)]

        split = predictor._assign_transfer_target_splits(samples, calibration_fraction=0.2, seed=1)

        split_values = {sample.split for sample in split}
        self.assertEqual(split_values, {"validation", "test"})
        self.assertGreater(sum(sample.split == "validation" for sample in split), 0)
        self.assertGreater(sum(sample.split == "test" for sample in split), 0)

    def test_policy_summary_reports_oracle_and_predictor_trigger_rates(self) -> None:
        rows = [
            {
                "policy_id": "p",
                "scenario": "clean",
                "selected_action": predictor.ACTION_NONE,
                "oracle_action": predictor.ACTION_NONE,
                "selected_true_utility": 0.0,
                "oracle_utility": 0.0,
            },
            {
                "policy_id": "p",
                "scenario": "clean",
                "selected_action": predictor.ACTION_B2,
                "oracle_action": predictor.ACTION_B2,
                "selected_true_utility": 1.0,
                "oracle_utility": 1.0,
            },
        ]

        summary = predictor._summarize_policy_rows(rows, group_fields=("policy_id",))

        self.assertEqual(summary[0]["predictor_trigger_count"], 1)
        self.assertEqual(summary[0]["oracle_trigger_count"], 1)
        self.assertEqual(summary[0]["predictor_trigger_rate"], 0.5)
        self.assertEqual(summary[0]["oracle_trigger_rate"], 0.5)

    def test_action_confusion_rows_include_all_action_pairs(self) -> None:
        rows = [
            {"policy_id": "p", "selected_action": predictor.ACTION_NONE, "oracle_action": predictor.ACTION_B2},
            {"policy_id": "p", "selected_action": predictor.ACTION_B3, "oracle_action": predictor.ACTION_B2},
        ]

        confusion = predictor._action_confusion_rows(rows)
        by_pair = {
            (row["oracle_action"], row["selected_action"]): row
            for row in confusion
            if row["policy_id"] == "p"
        }

        self.assertEqual(len(by_pair), len(predictor.ACTION_CLASSES) ** 2)
        self.assertEqual(by_pair[(predictor.ACTION_B2, predictor.ACTION_NONE)]["count"], 1)
        self.assertEqual(by_pair[(predictor.ACTION_B2, predictor.ACTION_B3)]["count"], 1)
        self.assertEqual(by_pair[(predictor.ACTION_B2, predictor.ACTION_B3)]["fraction_of_policy"], 0.5)

    def test_false_trigger_counts_zero_utility_as_no_gain(self) -> None:
        rows = [
            {
                "policy_id": "p",
                "scenario": "clean",
                "selected_action": predictor.ACTION_B2,
                "oracle_action": predictor.ACTION_NONE,
                "selected_true_utility": 0.0,
            }
        ]

        false_rows = predictor._false_trigger_rows(rows)
        false_summary = predictor._summarize_false_triggers(rows)

        self.assertEqual(len(false_rows), 1)
        self.assertEqual(false_summary[0]["false_trigger_count"], 1)


if __name__ == "__main__":
    unittest.main()
