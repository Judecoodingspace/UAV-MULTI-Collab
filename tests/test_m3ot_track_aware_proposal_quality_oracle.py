from scripts.run_m3ot_track_aware_proposal_quality_oracle import (
    FrameBlock,
    assign_track_label,
    best_gt_match,
    summarize_filter_by_block,
    track_visible_count,
)


class Args:
    neg_iou = 0.10
    retention_guard = 0.85
    rejectable_guard = 0.30
    ambiguous_guard = 0.30


def test_track_visible_count_uses_clipped_local_window():
    track_frames = {
        1: {7},
        2: {7},
        3: {7},
        4: set(),
        5: {7},
    }

    count, required = track_visible_count(
        track_frames,
        track_id=7,
        frame_id=1,
        window=5,
        frame_start=1,
        frame_end=5,
    )

    assert count == 3
    assert required == 3


def test_assign_track_label_positive_negative_and_ambiguous():
    track_frames = {10: {3}, 11: {3}, 12: {3}, 20: {4}}

    positive, pos_match = assign_track_label(
        best_track_id=3,
        best_iou=0.55,
        track_frames=track_frames,
        frame_id=11,
        match_iou=0.50,
        neg_iou=0.10,
        persistence_window=3,
        frame_start=1,
        frame_end=30,
    )
    negative, neg_match = assign_track_label(
        best_track_id=-1,
        best_iou=0.05,
        track_frames=track_frames,
        frame_id=11,
        match_iou=0.50,
        neg_iou=0.10,
        persistence_window=3,
        frame_start=1,
        frame_end=30,
    )
    ambiguous, amb_match = assign_track_label(
        best_track_id=4,
        best_iou=0.60,
        track_frames=track_frames,
        frame_id=20,
        match_iou=0.50,
        neg_iou=0.10,
        persistence_window=3,
        frame_start=1,
        frame_end=30,
    )

    assert positive == "positive"
    assert pos_match.track_id == 3
    assert pos_match.persistent is True
    assert negative == "negative"
    assert neg_match.track_id == -1
    assert ambiguous == "ambiguous"
    assert amb_match.track_id == 4
    assert amb_match.persistent is False


def test_best_gt_match_returns_best_track_and_iou():
    track_id, iou = best_gt_match(
        (0.0, 0.0, 10.0, 10.0),
        {
            1: (20.0, 20.0, 30.0, 30.0),
            2: (1.0, 1.0, 11.0, 11.0),
        },
    )

    assert track_id == 2
    assert iou > 0.65


def test_block_summary_acceptance_metrics():
    rows = [
        {
            "frame_id": 301,
            "match_iou": "0.50",
            "persistence_window": 3,
            "oracle_positive": 1,
            "oracle_negative": 0,
            "oracle_ambiguous": 0,
            "best_gt_iou": 0.60,
            "is_low_conf_promotion_like": 0,
            "is_high_conf": 1,
        },
        {
            "frame_id": 301,
            "match_iou": "0.50",
            "persistence_window": 3,
            "oracle_positive": 0,
            "oracle_negative": 1,
            "oracle_ambiguous": 0,
            "best_gt_iou": 0.02,
            "is_low_conf_promotion_like": 1,
            "is_high_conf": 0,
        },
    ]

    out = summarize_filter_by_block(rows, [FrameBlock("validation_301_400", 301, 400)], args=Args())

    assert out[0]["valid_proposal_retention"] == "1.000000"
    assert out[0]["invalid_low_conf_rejectable_rate"] == "1.000000"
    assert out[0]["ambiguous_rate"] == "0.000000"
    assert out[0]["passes_guard"] == 1
