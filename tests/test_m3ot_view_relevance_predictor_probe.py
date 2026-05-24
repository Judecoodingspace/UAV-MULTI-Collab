from scripts.run_m3ot_view_relevance_predictor_probe import (
    add_non_gt_proxy_features,
    merge_candidate_and_audit_rows,
)


def test_merge_candidate_and_audit_rows_uses_stable_key():
    candidate_rows = [
        {
            "frame_id": "2",
            "mode": "B3",
            "label": "1",
            "local_index": "4",
            "support_index": "7",
            "local_score": "0.2",
            "support_score": "0.8",
        }
    ]
    audit_rows = [
        {
            "frame_id": "2",
            "mode": "B3",
            "label": "1",
            "local_index": "4",
            "support_index": "7",
            "local_valid": "1",
            "target_visible_in_support": "1",
            "support_detected_same_track": "0",
            "support_relevant": "0",
        }
    ]

    out = merge_candidate_and_audit_rows(candidate_rows, audit_rows)

    assert len(out) == 1
    assert out[0]["local_valid"] == 1
    assert out[0]["target_visible_in_support"] == 1
    assert out[0]["support_detected_same_track"] == 0


def test_add_non_gt_proxy_features_reports_frame_mode_stats_and_deltas():
    rows = [
        {
            "frame_id": "1",
            "mode": "B3",
            "local_index": "0",
            "support_index": "1",
            "local_score": "0.2",
            "support_score": "0.9",
            "local_area": "100",
            "support_area": "150",
            "local_aspect": "2.0",
            "support_aspect": "1.0",
            "local_edge_distance": "10",
            "support_edge_distance": "5",
        },
        {
            "frame_id": "1",
            "mode": "B3",
            "local_index": "0",
            "support_index": "2",
            "local_score": "0.2",
            "support_score": "0.4",
            "local_area": "100",
            "support_area": "50",
            "local_aspect": "2.0",
            "support_aspect": "4.0",
            "local_edge_distance": "10",
            "support_edge_distance": "8",
        },
    ]

    out = add_non_gt_proxy_features(rows, support_high_conf=0.5)

    assert out[0]["frame_mode_candidate_count"] == 2.0
    assert out[0]["frame_mode_local_unique_count"] == 1.0
    assert out[0]["frame_mode_support_unique_count"] == 2.0
    assert out[0]["frame_mode_support_high_conf_count"] == 1.0
    assert out[0]["support_score_rank_desc"] == 1.0
    assert out[0]["support_score_quantile"] == 1.0
    assert out[0]["score_gap_support_minus_local"] == 0.7
    assert out[0]["abs_area_delta_rel"] == 0.5
    assert out[0]["abs_aspect_delta_rel"] == 0.5
    assert out[0]["min_edge_distance"] == 5.0
