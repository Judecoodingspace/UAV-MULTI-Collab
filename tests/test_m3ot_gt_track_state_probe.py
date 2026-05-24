from scripts.run_m3ot_gt_track_state_probe import (
    MotBox,
    build_track_ages,
    enrich_rows_with_gt_track,
    match_track,
)


def test_build_track_ages_resets_after_gap():
    gt_by_frame = {
        1: [MotBox(1, 7, (0.0, 0.0, 10.0, 10.0), 1.0)],
        2: [MotBox(2, 7, (0.0, 0.0, 10.0, 10.0), 1.0)],
        4: [MotBox(4, 7, (0.0, 0.0, 10.0, 10.0), 1.0)],
    }

    ages = build_track_ages(gt_by_frame)

    assert ages[(1, 7)] == 1
    assert ages[(2, 7)] == 2
    assert ages[(4, 7)] == 1


def test_match_track_returns_best_above_threshold():
    gt_by_frame = {
        5: [
            MotBox(5, 1, (0.0, 0.0, 10.0, 10.0), 0.8),
            MotBox(5, 2, (20.0, 20.0, 30.0, 30.0), 0.5),
        ]
    }
    ages = build_track_ages(gt_by_frame)

    matched = match_track((1.0, 1.0, 9.0, 9.0), 5, gt_by_frame, ages, iou_thres=0.5)

    assert matched.track_id == 1
    assert matched.age == 1
    assert matched.visibility == 0.8
    assert matched.iou > 0.5


def test_enrich_rows_sets_same_track_and_missing_values():
    rows = [
        {
            "frame_id": "1",
            "label": "1",
            "local_box": "0,0,10,10",
            "support_box": "0,0,10,10",
        },
        {
            "frame_id": "2",
            "label": "0",
            "local_box": "100,100,110,110",
            "support_box": "0,0,10,10",
        },
    ]
    gt_a = {
        1: [MotBox(1, 3, (0.0, 0.0, 10.0, 10.0), 0.9)],
        2: [MotBox(2, 3, (0.0, 0.0, 10.0, 10.0), 0.7)],
    }
    gt_b = {
        1: [MotBox(1, 3, (0.0, 0.0, 10.0, 10.0), 0.8)],
        2: [MotBox(2, 3, (0.0, 0.0, 10.0, 10.0), 0.6)],
    }

    enriched, timings = enrich_rows_with_gt_track(rows, gt_a, gt_b, gt_match_iou=0.5)

    assert len(timings) == 2
    assert enriched[0]["both_gt_matched"] == 1
    assert enriched[0]["same_gt_track_id"] == 1
    assert enriched[0]["min_gt_track_age"] == 1
    assert enriched[1]["both_gt_matched"] == 0
    assert enriched[1]["same_gt_track_id"] == 0
    assert enriched[1]["local_gt_track_id"] == -1
