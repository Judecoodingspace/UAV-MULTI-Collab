from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_transfer_calibration_curve.py"

spec = importlib.util.spec_from_file_location("run_transfer_calibration_curve", SCRIPT_PATH)
assert spec is not None
curve = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = curve
assert spec.loader is not None
spec.loader.exec_module(curve)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TransferCalibrationCurveTest(unittest.TestCase):
    def test_fraction_tags_and_prefixes_are_stable(self) -> None:
        self.assertEqual(curve._fraction_tag(0.0), "000")
        self.assertEqual(curve._fraction_tag(0.05), "005")
        self.assertEqual(curve._fraction_tag(0.4), "040")
        self.assertEqual(curve._eval_prefix(0.0), "transfer_zero_shot")
        self.assertEqual(curve._eval_prefix(0.2), "transfer_target_calibrated")

    def test_collect_results_merges_summary_false_trigger_and_confusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = curve._run_dir(root, 0.05, 11)
            prefix = curve._eval_prefix(0.05)
            _write_csv(
                run_dir / f"{prefix}_policy_summary.csv",
                [
                    {
                        "policy_id": "target_light_b2_vs_none",
                        "n_samples": 10,
                        "mean_true_utility": 0.06,
                        "oracle_capture_rate": 0.60,
                        "predictor_trigger_rate": 0.50,
                        "trigger_rate": 0.50,
                        "action_accuracy": 0.70,
                    }
                ],
            )
            _write_csv(
                run_dir / f"{prefix}_false_trigger_summary.csv",
                [
                    {
                        "policy_id": "target_light_b2_vs_none",
                        "false_trigger_rate": 0.30,
                        "false_trigger_per_trigger_rate": 0.60,
                        "false_trigger_count": 3,
                    }
                ],
            )
            _write_csv(
                run_dir / f"{prefix}_action_confusion.csv",
                [
                    {
                        "policy_id": "target_light_b2_vs_none",
                        "oracle_action": "B2_RECALL",
                        "selected_action": "B2_RECALL",
                        "count": 5,
                        "fraction_of_policy": 0.5,
                        "fraction_within_oracle_action": 1.0,
                    }
                ],
            )

            results = curve.collect_results(root, fractions=[0.05], seeds=[11])

            summary = results["calibration_curve_summary"]
            rank = results["policy_rank_summary"]
            confusion = results["action_confusion_summary"]
            self.assertEqual(len(summary), 1)
            self.assertEqual(float(summary[0]["false_trigger_rate"]), 0.30)
            self.assertTrue(summary[0]["meets_success"])
            self.assertEqual(rank[0]["rank_by_mean_utility"], 1)
            self.assertEqual(confusion[0]["total_count"], 5)
            self.assertTrue((root / "calibration_curve_summary.csv").is_file())
            self.assertTrue((root / "policy_rank_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
