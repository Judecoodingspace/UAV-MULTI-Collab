from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_phase2_scale_aware_gt import _parse_predictions  # noqa: E402


class ScaleAwareEvalTest(unittest.TestCase):
    def test_parse_predictions_accepts_multiple_target_class_ids(self) -> None:
        row = {
            "candidate_detections_json": json.dumps(
                {
                    "boxes_xyxy": [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
                    "scores": [0.9, 0.8, 0.7],
                    "classes": [3, 5, 0],
                }
            )
        }

        parsed = _parse_predictions(row, column="candidate_detections_json", pred_class_ids={3, 5, 8})

        self.assertEqual(len(parsed), 2)
        self.assertEqual([item.class_id for item in parsed], [3, 5])


if __name__ == "__main__":
    unittest.main()
