import csv

import numpy as np
import torch

from scripts.train_m3ot_proposal_quality_head import (
    FrameBlock,
    TEMPORAL_FEATURES,
    add_temporal_proposal_features,
    build_quality_head,
    load_labeled_samples,
    predict_quality_probs,
    proposal_quality_metrics,
    roi_meanmax_matrix_from_tensor,
    select_threshold,
)


def test_load_labeled_samples_filters_config_and_excludes_only_later(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [
        {
            "frame_id": 1,
            "proposal_index": 0,
            "score": 0.8,
            "class_id": 0,
            "box_xyxy": "0,0,10,20",
            "subset": "high_conf",
            "is_high_conf": 1,
            "is_low_conf_promotion_like": 0,
            "overlaps_b0": 1,
            "match_iou": "0.500000",
            "persistence_window": 3,
            "oracle_label": "positive",
            "proposal_count_frame": 4,
            "b0_count_frame": 2,
            "gt_count_frame": 3,
        },
        {
            "frame_id": 1,
            "proposal_index": 1,
            "score": 0.2,
            "class_id": 0,
            "box_xyxy": "1,1,11,21",
            "subset": "low_conf_promotion_like",
            "is_high_conf": 0,
            "is_low_conf_promotion_like": 1,
            "overlaps_b0": 0,
            "match_iou": "0.500000",
            "persistence_window": 3,
            "oracle_label": "ambiguous",
            "proposal_count_frame": 4,
            "b0_count_frame": 2,
            "gt_count_frame": 3,
        },
        {
            "frame_id": 1,
            "proposal_index": 2,
            "score": 0.1,
            "class_id": 0,
            "box_xyxy": "2,2,12,22",
            "subset": "low_conf_promotion_like",
            "is_high_conf": 0,
            "is_low_conf_promotion_like": 1,
            "overlaps_b0": 0,
            "match_iou": "0.300000",
            "persistence_window": 3,
            "oracle_label": "negative",
            "proposal_count_frame": 4,
            "b0_count_frame": 2,
            "gt_count_frame": 3,
        },
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    out = load_labeled_samples(
        path,
        frame_start=1,
        frame_end=5,
        match_iou=0.50,
        persistence_window=3,
        img_w=100,
        img_h=100,
    )

    assert len(out) == 2
    assert out[0]["label"] == 1
    assert out[0]["is_binary"] == 1
    assert out[1]["label"] == -1
    assert out[1]["is_binary"] == 0
    assert out[0]["area_frac"] == 0.02


def test_proposal_quality_metrics_reports_keep_and_reject_rates():
    probs = np.asarray([0.9, 0.8, 0.4, 0.1], dtype=np.float32)
    labels = np.asarray([1, 0, 1, 0], dtype=np.float32)

    metric = proposal_quality_metrics(probs, labels, threshold=0.5)

    assert metric["tp"] == 1
    assert metric["fp"] == 1
    assert metric["fn"] == 1
    assert metric["tn"] == 1
    assert metric["positive_retention"] == 0.5
    assert metric["negative_reject_rate"] == 0.5
    assert metric["kept_precision"] == 0.5


def test_select_threshold_requires_all_guard_blocks():
    probs = np.asarray([0.95, 0.70, 0.20, 0.10, 0.95, 0.65, 0.40, 0.30], dtype=np.float32)
    labels = np.asarray([1, 1, 0, 0, 1, 1, 0, 0], dtype=np.float32)
    frame_ids = np.asarray([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int32)

    selected, rule, rows = select_threshold(
        probs=probs,
        labels=labels,
        frame_ids=frame_ids,
        guard_blocks=[FrameBlock("a", 1, 1), FrameBlock("b", 2, 2)],
        thresholds=[0.50, 0.80],
        retention_guard=0.75,
        negative_reject_guard=0.50,
        kept_precision_guard=0.60,
    )

    assert selected == 0.50
    assert rule == "threshold_and_validation_guards"
    assert len(rows) == 4


def test_select_threshold_falls_back_when_no_threshold_passes():
    selected, rule, _rows = select_threshold(
        probs=np.asarray([0.9, 0.8], dtype=np.float32),
        labels=np.asarray([1, 0], dtype=np.float32),
        frame_ids=np.asarray([1, 1], dtype=np.int32),
        guard_blocks=[FrameBlock("a", 1, 1)],
        thresholds=[0.50],
        retention_guard=0.90,
        negative_reject_guard=0.90,
        kept_precision_guard=0.90,
    )

    assert selected == 0.5
    assert rule == "no_threshold_passed_selection_guards"


def test_roi_meanmax_matrix_from_tensor_keeps_valid_column():
    rois = torch.arange(2 * 1 * 2 * 2, dtype=torch.float32).reshape(2, 1, 2, 2)
    features, names = roi_meanmax_matrix_from_tensor(rois, np.asarray([1, 0], dtype=np.int8))

    assert names == ["roi_mean_c0", "roi_max_c0", "roi_valid"]
    assert features.shape == (2, 3)
    assert features[0].tolist() == [1.5, 3.0, 1.0]
    assert features[1].tolist() == [5.5, 7.0, 0.0]


def test_trainable_quality_head_returns_one_probability_per_roi():
    class Args:
        embed_dim = 8
        hidden_dim = 16
        part_k = 2

    model = build_quality_head("gem_proj_quality", in_channels=4, args=Args())
    rois = torch.rand(3, 4, 8, 8)

    probs = predict_quality_probs(model, rois=rois, device=torch.device("cpu"), batch_size=2)

    assert probs.shape == (3,)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_add_temporal_proposal_features_uses_past_track_state_only():
    rows = [
        {
            "frame_id": 1,
            "proposal_index": 0,
            "score": 0.8,
            "box_tuple": (0.0, 0.0, 10.0, 10.0),
            "proposal_count_frame": 2,
        },
        {
            "frame_id": 2,
            "proposal_index": 0,
            "score": 0.6,
            "box_tuple": (1.0, 0.0, 11.0, 10.0),
            "proposal_count_frame": 3,
        },
        {
            "frame_id": 7,
            "proposal_index": 0,
            "score": 0.3,
            "box_tuple": (1.0, 0.0, 11.0, 10.0),
            "proposal_count_frame": 1,
        },
    ]

    out = add_temporal_proposal_features(rows, iou_thres=0.3, max_gap=3, center_dist_diag_factor=0.0)

    assert all(name in out[0] for name in TEMPORAL_FEATURES)
    assert out[0]["track_age"] == 1
    assert out[0]["box_iou_prev"] == 0.0
    assert out[1]["track_age"] == 2
    assert out[1]["visibility_count_w3"] == 2
    assert out[1]["gap_since_last_match"] == 1
    assert np.isclose(out[1]["score_mean_w3"], 0.7)
    assert out[2]["track_age"] == 1
    assert out[2]["gap_since_last_match"] == 4
