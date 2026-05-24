from scripts.run_m3ot_local_proposal_validity_gate import (
    _threshold_grid,
    add_strict_local_tracklet_features,
    dedupe_local_candidates,
)


def test_dedupe_local_candidates_keeps_one_row_per_frame_local_index():
    rows = [
        {"frame_id": "10", "local_index": "2", "support_index": "1", "local_valid": "1", "local_score": "0.1"},
        {"frame_id": "10", "local_index": "2", "support_index": "3", "local_valid": "1", "local_score": "0.1"},
        {"frame_id": "10", "local_index": "4", "support_index": "1", "local_valid": "0", "local_score": "0.2"},
    ]

    out = dedupe_local_candidates(rows)

    assert len(out) == 2
    assert [(row["frame_id"], row["local_index"]) for row in out] == [("10", "2"), ("10", "4")]


def test_threshold_grid_includes_max_when_step_lands_on_it():
    assert _threshold_grid(0.50, 0.53, 0.01) == [0.50, 0.51, 0.52, 0.53]


def test_strict_local_tracklet_features_use_only_local_rows():
    rows = [
        {
            "frame_id": "1",
            "local_index": "0",
            "local_score": "0.20",
            "local_area": "100",
            "local_aspect": "1.0",
            "local_box": "0,0,10,10",
            "support_score": "0.99",
            "reid_similarity": "0.99",
        },
        {
            "frame_id": "2",
            "local_index": "0",
            "local_score": "0.30",
            "local_area": "100",
            "local_aspect": "1.0",
            "local_box": "1,0,11,10",
            "support_score": "0.01",
            "reid_similarity": "0.01",
        },
    ]

    out, per_frame_ms = add_strict_local_tracklet_features(rows, iou_thres=0.50, max_gap=5, window=5)

    assert per_frame_ms >= 0.0
    assert out[0]["strict_local_tracklet_iou050_local_only_track_age"] == 1
    assert out[1]["strict_local_tracklet_iou050_local_only_track_age"] == 2
    assert out[1]["strict_local_tracklet_iou050_local_only_visibility_window"] == 2
    assert out[1]["strict_local_tracklet_iou050_local_only_score_mean"] == 0.25
    assert out[1]["support_score"] == "0.01"
    assert out[1]["reid_similarity"] == "0.01"
