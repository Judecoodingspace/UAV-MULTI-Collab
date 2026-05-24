import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from detection.backend_review import (  # noqa: E402
    CandidateBox,
    CropTransform,
    augment_candidates,
    cluster_candidates,
    review_candidates,
    transform_box_to_base,
)


class BackendReviewTest(unittest.TestCase):
    def test_crop_transform_maps_view_box_to_base_coordinates(self):
        transform = CropTransform(
            view_id="uav_center_crop_090",
            crop_xyxy=(32.0, 25.6, 608.0, 486.4),
            view_width=640,
            view_height=512,
            base_width=640,
            base_height=512,
        )

        mapped = transform_box_to_base((0.0, 0.0, 640.0, 512.0), transform)

        self.assertEqual(mapped, (32.0, 25.6, 608.0, 486.4))

    def test_cluster_candidates_merges_same_class_overlapping_boxes(self):
        candidates = (
            CandidateBox((10, 10, 50, 50), 0.2, 2, "uav_a"),
            CandidateBox((12, 11, 52, 51), 0.3, 2, "uav_b"),
            CandidateBox((200, 200, 250, 250), 0.4, 2, "uav_c"),
        )

        clusters = cluster_candidates(candidates, iou_thres=0.3)

        self.assertEqual(sorted(len(cluster) for cluster in clusters), [1, 2])

    def test_review_keeps_multi_source_low_confidence_candidate(self):
        candidates = (
            CandidateBox((10, 10, 50, 50), 0.10, 2, "uav_a"),
            CandidateBox((12, 10, 52, 50), 0.12, 2, "uav_b"),
        )

        reviewed = review_candidates(
            candidates,
            final_score_thres=0.25,
            multi_source_score_thres=0.15,
            min_support_sources=2,
            support_bonus_per_extra_source=0.05,
        )

        self.assertEqual(len(reviewed), 1)
        self.assertEqual(reviewed[0].support_count, 2)
        self.assertGreaterEqual(reviewed[0].score, 0.15)

    def test_review_does_not_merge_different_classes(self):
        candidates = (
            CandidateBox((10, 10, 50, 50), 0.20, 2, "uav_a"),
            CandidateBox((12, 10, 52, 50), 0.20, 0, "uav_b"),
        )

        clusters = cluster_candidates(candidates, iou_thres=0.3)

        self.assertEqual(len(clusters), 2)

    def test_augment_keeps_base_and_adds_multi_source_new_target(self):
        base = (
            CandidateBox((10, 10, 50, 50), 0.80, 2, "uav_identity"),
        )
        proposals = (
            CandidateBox((10, 10, 50, 50), 0.20, 2, "uav_a"),
            CandidateBox((12, 10, 52, 50), 0.20, 2, "uav_b"),
            CandidateBox((100, 100, 140, 140), 0.10, 2, "uav_a"),
            CandidateBox((102, 100, 142, 140), 0.12, 2, "uav_b"),
        )

        augmented = augment_candidates(
            base,
            proposals,
            multi_source_score_thres=0.15,
            min_support_sources=2,
            conflict_iou_thres=0.5,
        )

        self.assertEqual(len(augmented), 2)
        self.assertEqual(augmented[0].score, 0.80)

    def test_augment_does_not_add_single_source_candidate(self):
        base = ()
        proposals = (
            CandidateBox((100, 100, 140, 140), 0.80, 2, "uav_a"),
        )

        augmented = augment_candidates(
            base,
            proposals,
            multi_source_score_thres=0.15,
            min_support_sources=2,
        )

        self.assertEqual(len(augmented), 0)


if __name__ == "__main__":
    unittest.main()
