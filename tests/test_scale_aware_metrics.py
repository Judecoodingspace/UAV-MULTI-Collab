from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.scale_aware_metrics import (  # noqa: E402
    LabeledBox,
    ScoredBox,
    bucket_for_box,
    compute_count_metrics,
)


class ScaleAwareMetricsTest(unittest.TestCase):
    def test_bucket_for_box_uses_area_ratio_thresholds(self) -> None:
        self.assertEqual(
            bucket_for_box((0.0, 0.0, 5.0, 5.0), image_width=100, image_height=100),
            "small",
        )
        self.assertEqual(
            bucket_for_box((0.0, 0.0, 10.0, 10.0), image_width=100, image_height=100),
            "medium",
        )
        self.assertEqual(
            bucket_for_box((0.0, 0.0, 30.0, 30.0), image_width=100, image_height=100),
            "large",
        )

    def test_recall_is_reported_per_gt_scale_bucket(self) -> None:
        gt_boxes = [
            LabeledBox((0.0, 0.0, 5.0, 5.0), class_id=1),
            LabeledBox((50.0, 50.0, 90.0, 90.0), class_id=1),
        ]
        pred_boxes = [
            ScoredBox(0.9, (0.0, 0.0, 5.0, 5.0), class_id=1),
        ]

        metrics = compute_count_metrics(
            gt_boxes,
            pred_boxes,
            image_width=100,
            image_height=100,
            iou_thres=0.5,
            score_thres=0.25,
        )

        self.assertEqual(metrics["overall"].tp, 1)
        self.assertEqual(metrics["overall"].fn, 1)
        self.assertEqual(metrics["small"].tp, 1)
        self.assertEqual(metrics["small"].fn, 0)
        self.assertEqual(metrics["large"].tp, 0)
        self.assertEqual(metrics["large"].fn, 1)

    def test_bucket_ap_ignores_detections_matching_other_gt_scales(self) -> None:
        gt_boxes = [
            LabeledBox((0.0, 0.0, 5.0, 5.0), class_id=1),
            LabeledBox((50.0, 50.0, 90.0, 90.0), class_id=1),
        ]
        pred_boxes = [
            ScoredBox(0.99, (50.0, 50.0, 90.0, 90.0), class_id=1),
            ScoredBox(0.50, (0.0, 0.0, 5.0, 5.0), class_id=1),
        ]

        metrics = compute_count_metrics(
            gt_boxes,
            pred_boxes,
            image_width=100,
            image_height=100,
            iou_thres=0.5,
            score_thres=0.25,
        )

        self.assertTrue(math.isclose(metrics["small"].ap50, 1.0))
        self.assertTrue(math.isclose(metrics["large"].ap50, 1.0))


if __name__ == "__main__":
    unittest.main()
