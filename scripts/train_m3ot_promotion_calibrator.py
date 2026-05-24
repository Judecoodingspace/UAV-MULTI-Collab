#!/usr/bin/env python3
"""Train a lightweight promotion calibrator for M3OT ReID-gated fusion."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_m3ot_reid_gated_fusion as fusion  # noqa: E402
from detection.backend_review import CandidateBox, iou_xyxy  # noqa: E402
from detection.yolo_reid import (  # noqa: E402
    FrozenYoloLayerExtractor,
    build_head_from_checkpoint,
    fmt_float,
    list_images,
    load_mot_gt,
    write_csv,
)


FEATURE_NAMES = (
    "local_score",
    "support_score",
    "reid_similarity",
    "reid_margin",
    "local_quality",
    "support_quality",
    "mutual",
    "temporal_count",
    "tracklet_score_after",
    "tracklet_age",
    "tracklet_frame_gap",
    "local_area",
    "local_aspect",
    "local_edge_distance",
    "support_area",
    "support_aspect",
    "support_edge_distance",
)

PSEUDO_TEMPORAL_FEATURE_NAMES = (
    "local_tracklet_age",
    "support_visibility",
    "tracklet_score_window_std",
    "reid_similarity_window_mean",
    "window_actual_span_frames",
    "local_window_actual_span_frames",
    "support_window_actual_span_frames",
    "local_score_delta_rel",
    "support_score_delta_rel",
    "reid_similarity_delta_rel",
)


@dataclass(frozen=True)
class PseudoTrackEvent:
    frame_id: int
    local_box: tuple[float, float, float, float]
    support_box: tuple[float, float, float, float]
    local_score: float
    support_score: float
    reid_similarity: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M3OT promotion calibrator.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=300)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--roi-size", type=int, default=8)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--min-roi-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--target-class-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--eval-iou-thres", type=float, default=0.50)
    parser.add_argument("--base-conflict-iou-thres", type=float, default=0.50)
    parser.add_argument("--quality-local-min-score", type=float, default=0.08)
    parser.add_argument("--quality-support-min-score", type=float, default=0.25)
    parser.add_argument("--quality-min-area", type=float, default=16.0)
    parser.add_argument("--quality-max-area-frac", type=float, default=0.20)
    parser.add_argument("--quality-min-aspect", type=float, default=0.20)
    parser.add_argument("--quality-max-aspect", type=float, default=5.0)
    parser.add_argument("--quality-edge-margin", type=float, default=1.0)
    parser.add_argument("--mutual-min-margin", type=float, default=0.03)
    parser.add_argument("--temporal-window", type=int, default=5)
    parser.add_argument("--temporal-min-support", type=int, default=2)
    parser.add_argument("--temporal-track-iou-thres", type=float, default=0.30)
    parser.add_argument("--soft-tracklet-decay", type=float, default=0.85)
    parser.add_argument("--soft-tracklet-max-gap", type=int, default=5)
    parser.add_argument("--soft-tracklet-iou-thres", type=float, default=0.10)
    parser.add_argument("--soft-tracklet-center-dist-diag-factor", type=float, default=2.0)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--validation-tail-frac", type=float, default=0.20)
    parser.add_argument("--samples-only", action="store_true", help="Only write labeled candidate samples; skip logistic training.")
    parser.add_argument(
        "--include-pseudo-temporal-features",
        action="store_true",
        help="Append pseudo-tracklet temporal probe columns to samples and training features.",
    )
    return parser.parse_args()


def _aligned_frame_ids(images_a: Mapping[int, Path], images_b: Mapping[int, Path], *, start: int, end: int) -> List[int]:
    common = sorted(set(images_a) & set(images_b))
    return [frame_id for frame_id in common if int(start) <= frame_id <= int(end)]


def _support_b2_candidates(source_b: fusion.FrameSource) -> List[CandidateBox]:
    support = list(source_b.b0)
    seen = {tuple(item.box) for item in support}
    for candidate in source_b.b1:
        if tuple(candidate.box) in seen:
            continue
        support.append(candidate)
    return support


def _label_for_candidate(candidate: CandidateBox, gt_boxes: Sequence[Any], *, iou_thres: float) -> int:
    return int(any(iou_xyxy(candidate.box, gt.box) >= float(iou_thres) for gt in gt_boxes))


def _delta_rel(current: float, previous: float, *, eps: float = 1e-6) -> float:
    return (float(current) - float(previous)) / max(abs(float(previous)), float(eps))


def _window_stats(
    *,
    frame_id: int,
    local_candidate: CandidateBox,
    support_candidate: CandidateBox,
    reid_similarity: float,
    pseudo_history: Sequence[PseudoTrackEvent],
    args: argparse.Namespace,
) -> Dict[str, float]:
    min_frame = int(frame_id) - max(0, int(args.temporal_window))
    history = [
        event
        for event in pseudo_history
        if min_frame <= int(event.frame_id) < int(frame_id)
    ]
    iou_thres = float(args.temporal_track_iou_thres)
    local_matches = [event for event in history if iou_xyxy(local_candidate.box, event.local_box) >= iou_thres]
    support_matches = [event for event in history if iou_xyxy(support_candidate.box, event.support_box) >= iou_thres]
    all_matches = [*local_matches, *support_matches]

    local_span = int(frame_id) - min((int(event.frame_id) for event in local_matches), default=int(frame_id))
    support_span = int(frame_id) - min((int(event.frame_id) for event in support_matches), default=int(frame_id))
    window_span = int(frame_id) - min((int(event.frame_id) for event in all_matches), default=int(frame_id))

    local_prev = max(local_matches, key=lambda event: int(event.frame_id), default=None)
    support_prev = max(support_matches, key=lambda event: int(event.frame_id), default=None)
    sim_values = [float(event.reid_similarity) for event in local_matches]
    sim_values.append(float(reid_similarity))

    return {
        "local_tracklet_age": float(len(local_matches) + 1),
        "support_visibility": float(len(support_matches) + 1),
        "tracklet_score_window_std": float(statistics.pstdev(sim_values)) if len(sim_values) > 1 else 0.0,
        "reid_similarity_window_mean": float(sum(sim_values) / max(len(sim_values), 1)),
        "window_actual_span_frames": float(window_span),
        "local_window_actual_span_frames": float(local_span),
        "support_window_actual_span_frames": float(support_span),
        "local_score_delta_rel": _delta_rel(
            float(local_candidate.score),
            float(local_prev.local_score) if local_prev is not None else float(local_candidate.score),
        ),
        "support_score_delta_rel": _delta_rel(
            float(support_candidate.score),
            float(support_prev.support_score) if support_prev is not None else float(support_candidate.score),
        ),
        "reid_similarity_delta_rel": _delta_rel(
            float(reid_similarity),
            float(local_prev.reid_similarity) if local_prev is not None else float(reid_similarity),
        ),
    }


def _rows_for_mode(
    *,
    mode: str,
    frame_id: int,
    local_candidates: Sequence[CandidateBox],
    support_candidates: Sequence[CandidateBox],
    gt_boxes: Sequence[Any],
    a_layer: torch.Tensor,
    b_layer: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    temporal_history: List[fusion.TemporalEvent],
    pseudo_history: List[PseudoTrackEvent],
    soft_tracklets: List[fusion.SoftTracklet],
    next_tracklet_id: int,
) -> tuple[List[Dict[str, object]], List[fusion.TemporalEvent], List[PseudoTrackEvent], List[fusion.SoftTracklet], int]:
    local_records = fusion._roi_records(local_candidates, a_layer, args=args)
    support_records = fusion._roi_records(support_candidates, b_layer, args=args)
    if not local_records or not support_records:
        return [], [], [], soft_tracklets, next_tracklet_id

    local_emb = fusion._embed_rois(model, local_records, device=device, batch_size=int(args.eval_batch_size))
    support_emb = fusion._embed_rois(model, support_records, device=device, batch_size=int(args.eval_batch_size))
    scores = local_emb @ support_emb.T
    support_best_local = np.argmax(scores, axis=0) if scores.size else np.zeros((0,), dtype=np.int64)
    rows: List[Dict[str, object]] = []
    new_events: List[fusion.TemporalEvent] = []
    new_pseudo_events: List[PseudoTrackEvent] = []

    for local_idx, local_record in enumerate(local_records):
        best_support_idx = int(np.argmax(scores[local_idx]))
        support_record = support_records[best_support_idx]
        best_sim = float(scores[local_idx, best_support_idx])
        sorted_scores = np.sort(scores[local_idx])
        second_best = float(sorted_scores[-2]) if sorted_scores.size >= 2 else float("-inf")
        margin = best_sim - second_best if math.isfinite(second_best) else 0.0
        local_quality = fusion._box_quality_pass(
            local_record.candidate,
            min_score=float(args.quality_local_min_score),
            args=args,
        )
        support_quality = fusion._box_quality_pass(
            support_record.candidate,
            min_score=float(args.quality_support_min_score),
            args=args,
        )
        mutual = (
            int(support_best_local[best_support_idx]) == int(local_idx)
            and margin >= float(args.mutual_min_margin)
        )
        temporal_count = fusion._temporal_support_count(
            temporal_history,
            frame_id=frame_id,
            box=local_record.candidate.box,
            args=args,
        )
        tracklet_id, _score_before, score_after, frame_gap, age, soft_tracklets = fusion._update_soft_tracklet(
            soft_tracklets,
            next_tracklet_id=int(next_tracklet_id),
            frame_id=frame_id,
            box=local_record.candidate.box,
            support_score=best_sim,
            args=args,
        )
        if int(tracklet_id) >= int(next_tracklet_id):
            next_tracklet_id = int(tracklet_id) + 1
        features = fusion._promotion_features(
            local_candidate=local_record.candidate,
            support_candidate=support_record.candidate,
            reid_similarity=best_sim,
            reid_margin=margin,
            local_quality=local_quality,
            support_quality=support_quality,
            mutual=mutual,
            temporal_count=temporal_count,
            tracklet_score_after=score_after,
            tracklet_age=age,
            tracklet_frame_gap=frame_gap,
            args=args,
        )
        features.update(
            _window_stats(
                frame_id=frame_id,
                local_candidate=local_record.candidate,
                support_candidate=support_record.candidate,
                reid_similarity=best_sim,
                pseudo_history=pseudo_history,
                args=args,
            )
        )
        label = _label_for_candidate(local_record.candidate, gt_boxes, iou_thres=float(args.eval_iou_thres))
        row: Dict[str, object] = {
            "frame_id": int(frame_id),
            "mode": mode,
            "label": int(label),
            "local_index": int(local_record.local_index),
            "support_index": int(support_record.local_index),
            "local_box": ",".join(fmt_float(float(value)) for value in local_record.candidate.box),
            "support_box": ",".join(fmt_float(float(value)) for value in support_record.candidate.box),
        }
        row.update({name: fmt_float(float(features[name])) for name in (*FEATURE_NAMES, *PSEUDO_TEMPORAL_FEATURE_NAMES)})
        rows.append(row)
        if label:
            new_events.append(
                fusion.TemporalEvent(
                    frame_id=int(frame_id),
                    box=tuple(float(value) for value in local_record.candidate.box),
                    similarity=best_sim,
                )
            )
        new_pseudo_events.append(
            PseudoTrackEvent(
                frame_id=int(frame_id),
                local_box=tuple(float(value) for value in local_record.candidate.box),
                support_box=tuple(float(value) for value in support_record.candidate.box),
                local_score=float(local_record.candidate.score),
                support_score=float(support_record.candidate.score),
                reid_similarity=float(best_sim),
            )
        )
    return rows, new_events, new_pseudo_events, soft_tracklets, next_tracklet_id


def _sigmoid_array(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def _train_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, float]:
    weights = np.zeros((x_train.shape[1],), dtype=np.float32)
    bias = 0.0
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    sample_weight = np.where(y_train > 0.5, len(y_train) / (2.0 * pos), len(y_train) / (2.0 * neg)).astype(np.float32)
    for _ in range(int(epochs)):
        logits = x_train @ weights + bias
        probs = _sigmoid_array(logits)
        error = (probs - y_train) * sample_weight
        grad_w = (x_train.T @ error) / float(len(y_train)) + float(l2) * weights
        grad_b = float(error.mean())
        weights -= float(lr) * grad_w.astype(np.float32)
        bias -= float(lr) * grad_b
    return weights, float(bias)


def _metrics_at_threshold(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = probs >= float(threshold)
    truth = labels > 0.5
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _save_calibrator(
    path: Path,
    *,
    feature_names: Sequence[str],
    mean: np.ndarray,
    scale: np.ndarray,
    weights: np.ndarray,
    bias: float,
    train_summary: Mapping[str, object],
) -> None:
    payload = {
        "model_type": "logreg_numpy",
        "feature_names": list(feature_names),
        "mean": [float(value) for value in mean],
        "scale": [float(value) for value in scale],
        "weights": [float(value) for value in weights],
        "bias": float(bias),
        "train_summary": dict(train_summary),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images_a = list_images(args.source_a_image_dir)
    images_b = list_images(args.source_b_image_dir)
    gt_a = load_mot_gt(args.source_a_gt)
    frame_ids = _aligned_frame_ids(images_a, images_b, start=int(args.frame_start), end=int(args.frame_end))
    if not frame_ids:
        raise RuntimeError("No aligned frames found")

    device = torch.device(args.device)
    extractor = FrozenYoloLayerExtractor(weights=args.weights, device=args.device, layer=int(args.layer))
    reid_model = build_head_from_checkpoint(args.head_checkpoint, in_channels=64, variant="gem_proj", map_location="cpu")

    all_rows: List[Dict[str, object]] = []
    temporal_histories = {"B3": [], "B2": []}
    pseudo_histories = {"B3": [], "B2": []}
    soft_tracklets = {"B3": [], "B2": []}
    next_tracklet_ids = {"B3": 1, "B2": 1}

    for frame_id in frame_ids:
        source_a = fusion._extract_frame_source(extractor, image_path=images_a[frame_id], source_id=str(args.source_a_id), args=args)
        source_b = fusion._extract_frame_source(extractor, image_path=images_b[frame_id], source_id=str(args.source_b_id), args=args)
        gt_boxes = fusion._gt_boxes_for_frame(gt_a.get(frame_id, {}), orig_w=source_a.orig_w, orig_h=source_a.orig_h, args=args)
        local_low = fusion._low_conf_local_candidates(source_a.b1, source_a.b0, args=args)

        for mode, support_candidates in (
            ("B3", list(source_b.b0)),
            ("B2", _support_b2_candidates(source_b)),
        ):
            temporal_histories[mode] = fusion._prune_temporal_history(temporal_histories[mode], frame_id=frame_id, args=args)
            pseudo_histories[mode] = [
                event
                for event in pseudo_histories[mode]
                if int(event.frame_id) >= int(frame_id) - max(0, int(args.temporal_window))
            ]
            soft_tracklets[mode] = fusion._prune_soft_tracklets(soft_tracklets[mode], frame_id=frame_id, args=args)
            rows, events, pseudo_events, soft_tracklets[mode], next_tracklet_ids[mode] = _rows_for_mode(
                mode=mode,
                frame_id=frame_id,
                local_candidates=local_low,
                support_candidates=support_candidates,
                gt_boxes=gt_boxes,
                a_layer=source_a.layer_output,
                b_layer=source_b.layer_output,
                model=reid_model,
                device=device,
                args=args,
                temporal_history=temporal_histories[mode],
                pseudo_history=pseudo_histories[mode],
                soft_tracklets=soft_tracklets[mode],
                next_tracklet_id=next_tracklet_ids[mode],
            )
            temporal_histories[mode].extend(events)
            pseudo_histories[mode].extend(pseudo_events)
            all_rows.extend(rows)
        if frame_id % 50 == 0:
            print(f"processed_frame={frame_id}")

    if not all_rows:
        raise RuntimeError("No calibrator samples generated")
    labels = np.asarray([float(row["label"]) for row in all_rows], dtype=np.float32)
    active_feature_names = (
        (*FEATURE_NAMES, *PSEUDO_TEMPORAL_FEATURE_NAMES)
        if bool(args.include_pseudo_temporal_features)
        else FEATURE_NAMES
    )
    sample_fields = ["frame_id", "mode", "label", "local_index", "support_index", *active_feature_names, "local_box", "support_box"]
    write_csv(output_dir / "calibrator_samples.csv", all_rows, sample_fields)
    if args.samples_only:
        summary = {
            "samples": int(len(all_rows)),
            "positive": int(labels.sum()),
            "negative": int(len(labels) - labels.sum()),
        }
        (output_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "source_a_id": args.source_a_id,
                    "source_b_id": args.source_b_id,
                    "weights": str(args.weights),
                    "head_checkpoint": str(args.head_checkpoint),
                    "frame_range": f"{args.frame_start}-{args.frame_end}",
                    "device": str(args.device),
                    "feature_names": active_feature_names,
                    "samples_only": True,
                    "summary": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("=" * 96)
        print(f"samples={summary['samples']} positive={summary['positive']} negative={summary['negative']}")
        print(f"saved: {output_dir / 'calibrator_samples.csv'}")
        print("=" * 96)
        return
    if labels.sum() == 0 or labels.sum() == len(labels):
        raise RuntimeError("Calibrator labels need both positive and negative examples")
    x = np.asarray([[float(row[name]) for name in active_feature_names] for row in all_rows], dtype=np.float32)

    frames = np.asarray([int(row["frame_id"]) for row in all_rows], dtype=np.int32)
    split_frame = frame_ids[int(max(0, min(len(frame_ids) - 1, round(len(frame_ids) * (1.0 - float(args.validation_tail_frac))))))]
    train_mask = frames < int(split_frame)
    if train_mask.sum() < 10 or (~train_mask).sum() < 10:
        train_mask = np.zeros((len(all_rows),), dtype=bool)
        train_mask[: int(0.8 * len(all_rows))] = True

    mean = x[train_mask].mean(axis=0)
    scale = x[train_mask].std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    x_scaled = (x - mean) / scale
    weights, bias = _train_logistic(
        x_scaled[train_mask],
        labels[train_mask],
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
    )
    probs = _sigmoid_array(x_scaled @ weights + bias)
    thresholds = np.asarray([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80], dtype=np.float32)
    metric_rows: List[Dict[str, object]] = []
    for split_name, mask in (("train", train_mask), ("validation", ~train_mask), ("all", np.ones_like(train_mask, dtype=bool))):
        for threshold in thresholds:
            metric = _metrics_at_threshold(probs[mask], labels[mask], float(threshold))
            metric_rows.append(
                {
                    "split": split_name,
                    "threshold": fmt_float(float(threshold)),
                    "n": int(mask.sum()),
                    "positive": int(labels[mask].sum()),
                    "tp": int(metric["tp"]),
                    "fp": int(metric["fp"]),
                    "fn": int(metric["fn"]),
                    "precision": fmt_float(metric["precision"]),
                    "recall": fmt_float(metric["recall"]),
                    "f1": fmt_float(metric["f1"]),
                }
            )
    val_rows = [row for row in metric_rows if row["split"] == "validation"]
    best_val = max(val_rows, key=lambda row: float(row["f1"]))
    summary = {
        "samples": int(len(all_rows)),
        "positive": int(labels.sum()),
        "train_samples": int(train_mask.sum()),
        "validation_samples": int((~train_mask).sum()),
        "best_validation_threshold": best_val["threshold"],
        "best_validation_f1": best_val["f1"],
    }

    write_csv(
        output_dir / "calibrator_training_summary.csv",
        metric_rows,
        ["split", "threshold", "n", "positive", "tp", "fp", "fn", "precision", "recall", "f1"],
    )
    _save_calibrator(
        output_dir / "calibrator_logreg.json",
        feature_names=active_feature_names,
        mean=mean,
        scale=scale,
        weights=weights,
        bias=bias,
        train_summary=summary,
    )
    _save_calibrator(
        output_dir / "calibrator_best.json",
        feature_names=active_feature_names,
        mean=mean,
        scale=scale,
        weights=weights,
        bias=bias,
        train_summary=summary,
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "source_a_id": args.source_a_id,
                "source_b_id": args.source_b_id,
                "weights": str(args.weights),
                "head_checkpoint": str(args.head_checkpoint),
                "frame_range": f"{args.frame_start}-{args.frame_end}",
                "device": str(args.device),
                "feature_names": active_feature_names,
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("=" * 96)
    print(f"samples={summary['samples']} positive={summary['positive']}")
    print(f"best_validation_threshold={summary['best_validation_threshold']} best_validation_f1={summary['best_validation_f1']}")
    print(f"saved: {output_dir / 'calibrator_best.json'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
