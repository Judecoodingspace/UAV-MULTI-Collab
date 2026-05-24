from scripts.run_m3ot_view_relevance_audit import (
    _aggregate_candidate_rows,
    _aggregate_frame_rows,
)


def test_aggregate_candidate_rows_counts_requested_quadrants():
    rows = [
        {"frame_id": 1, "local_valid": 1, "support_relevant": 1, "support_detected_same_track": 1, "target_visible_in_support": 1, "support_high_conf": 1, "high_conf_support_noise": 0, "false_local_with_support_evidence": 0},
        {"frame_id": 1, "local_valid": 1, "support_relevant": 0, "support_detected_same_track": 0, "target_visible_in_support": 1, "support_high_conf": 1, "high_conf_support_noise": 1, "false_local_with_support_evidence": 0},
        {"frame_id": 2, "local_valid": 0, "support_relevant": 1, "support_detected_same_track": 0, "target_visible_in_support": 0, "support_high_conf": 1, "high_conf_support_noise": 1, "false_local_with_support_evidence": 1},
        {"frame_id": 2, "local_valid": 0, "support_relevant": 0, "support_detected_same_track": 0, "target_visible_in_support": 0, "support_high_conf": 0, "high_conf_support_noise": 0, "false_local_with_support_evidence": 0},
    ]

    out = _aggregate_candidate_rows(rows, name="test", frame_start=1, frame_end=2)

    assert out["candidate_rows"] == 4
    assert out["local_valid1_support_relevant1"] == 1
    assert out["local_valid1_support_relevant0"] == 1
    assert out["local_valid0_support_relevant1"] == 1
    assert out["local_valid0_support_relevant0"] == 1
    assert out["local_valid_but_no_support_rate"] == "0.500000"
    assert out["support_detected_same_track_rate"] == "0.500000"
    assert out["support_noise_rate"] == "0.666667"
    assert out["false_local_with_support_evidence_rate"] == "0.500000"


def test_aggregate_frame_rows_reports_shared_track_quantiles():
    rows = [
        {"frame_id": 1, "target_track_count": 2, "support_track_count": 2, "shared_track_count": 1, "shared_track_ratio_target": "0.500000"},
        {"frame_id": 2, "target_track_count": 4, "support_track_count": 1, "shared_track_count": 1, "shared_track_ratio_target": "0.250000"},
        {"frame_id": 3, "target_track_count": 0, "support_track_count": 1, "shared_track_count": 0, "shared_track_ratio_target": ""},
    ]

    out = _aggregate_frame_rows(rows, name="test", frame_start=1, frame_end=3)

    assert out["frames"] == 3
    assert out["frames_with_target_tracks"] == 2
    assert out["frames_with_shared_tracks"] == 2
    assert out["frame_shared_track_ratio_mean"] == "0.375000"
    assert out["frame_shared_track_ratio_p50"] == "0.375000"
