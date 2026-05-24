#!/usr/bin/env python3
"""Run M3OT cross-UAV ReID-gated proposal fusion."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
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

import run_backend_review_experiment as backend_exp  # noqa: E402
from detection.backend_review import (  # noqa: E402
    CandidateBox,
    CropTransform,
    ReviewedBox,
    augment_candidates,
    candidates_to_json,
    iou_xyxy,
    review_candidates,
)
from detection.scale_aware_metrics import LabeledBox, ScoredBox, compute_count_metrics  # noqa: E402
from detection.yolo_reid import (  # noqa: E402
    FrozenYoloLayerExtractor,
    build_head_from_checkpoint,
    embed_tensor,
    feature_roi_xyxy,
    fmt_float,
    list_images,
    load_mot_gt,
    scale_xyxy,
    write_csv,
    xywh_to_xyxy,
)


@dataclass(frozen=True)
class FrameSource:
    layer_output: torch.Tensor
    raw_output: Any
    orig_w: int
    orig_h: int
    b0: tuple[CandidateBox, ...]
    b1: tuple[CandidateBox, ...]


@dataclass(frozen=True)
class ReIDRoi:
    candidate: CandidateBox
    roi: torch.Tensor
    local_index: int


@dataclass(frozen=True)
class GateConfig:
    suffix: str
    mode: str
    use_quality: bool
    use_mutual: bool
    use_temporal: bool
    use_soft_tracklet: bool = False
    use_calibrator: bool = False


@dataclass(frozen=True)
class TemporalEvent:
    frame_id: int
    box: tuple[float, float, float, float]
    similarity: float


@dataclass
class SoftTracklet:
    tracklet_id: int
    last_frame_id: int
    last_box: tuple[float, float, float, float]
    score: float
    age: int


@dataclass(frozen=True)
class PromotionCalibrator:
    model_type: str
    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ReID-gated M3OT proposal fusion.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=301)
    parser.add_argument("--frame-end", type=int, default=600)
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
    parser.add_argument("--promote-nms-iou-thres", type=float, default=0.50)
    parser.add_argument("--image-cluster-iou-thres", type=float, default=0.30)
    parser.add_argument("--image-center-dist-diag-factor", type=float, default=0.30)
    parser.add_argument("--image-review-final-score-thres", type=float, default=0.25)
    parser.add_argument("--image-review-multi-source-score-thres", type=float, default=0.80)
    parser.add_argument("--image-review-min-support-sources", type=int, default=2)
    parser.add_argument("--image-support-bonus-per-extra-source", type=float, default=0.05)
    parser.add_argument("--b3-reid-thresholds", type=float, nargs="+", default=[0.65, 0.70, 0.75, 0.80])
    parser.add_argument("--b2-reid-thresholds", type=float, nargs="+", default=[0.55, 0.60, 0.65, 0.70])
    parser.add_argument("--enhanced-gates", action="store_true")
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
    parser.add_argument("--soft-tracklet-gates", action="store_true")
    parser.add_argument("--soft-tracklet-thresholds", type=float, nargs="+", default=[0.80, 1.20, 1.60])
    parser.add_argument("--soft-tracklet-decay", type=float, default=0.85)
    parser.add_argument("--soft-tracklet-max-gap", type=int, default=5)
    parser.add_argument("--soft-tracklet-iou-thres", type=float, default=0.10)
    parser.add_argument("--soft-tracklet-center-dist-diag-factor", type=float, default=2.0)
    parser.add_argument("--learned-calibrator-gates", action="store_true")
    parser.add_argument("--calibrator-checkpoint", type=Path)
    parser.add_argument("--calibrator-thresholds", type=float, nargs="+", default=[0.30, 0.40, 0.50, 0.60, 0.70])
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _aligned_frame_ids(images_a: Mapping[int, Path], images_b: Mapping[int, Path], *, start: int, end: int) -> List[int]:
    common = sorted(set(images_a) & set(images_b))
    return [frame_id for frame_id in common if int(start) <= frame_id <= int(end)]


def _transform(args: argparse.Namespace) -> CropTransform:
    return CropTransform(
        view_id="real_source_identity",
        crop_xyxy=(0.0, 0.0, float(args.img_w), float(args.img_h)),
        view_width=int(args.img_w),
        view_height=int(args.img_h),
        base_width=int(args.img_w),
        base_height=int(args.img_h),
    )


def _postprocess_actions(
    raw_output: Any,
    *,
    source_id: str,
    args: argparse.Namespace,
    num_classes: int,
) -> tuple[tuple[CandidateBox, ...], tuple[CandidateBox, ...]]:
    target_class_ids = {int(value) for value in args.target_class_ids}
    transform = _transform(args)
    b0, _ = backend_exp._postprocess_candidates(
        raw_output,
        source_id=source_id,
        transform=transform,
        conf_thres=float(args.bbox_conf_thres),
        nms_iou_thres=float(args.nms_iou_thres),
        max_det=int(args.max_det),
        num_classes=num_classes,
        target_class_ids=target_class_ids,
    )
    b1, _ = backend_exp._postprocess_candidates(
        raw_output,
        source_id=source_id,
        transform=transform,
        conf_thres=float(args.proposal_conf_thres),
        nms_iou_thres=float(args.nms_iou_thres),
        max_det=int(args.proposal_max_det),
        num_classes=num_classes,
        target_class_ids=target_class_ids,
    )
    return b0, b1


def _extract_frame_source(
    extractor: FrozenYoloLayerExtractor,
    *,
    image_path: Path,
    source_id: str,
    args: argparse.Namespace,
) -> FrameSource:
    layer_output, raw_output, orig_w, orig_h = extractor.layer_and_raw_output(
        image_path,
        img_w=int(args.img_w),
        img_h=int(args.img_h),
    )
    b0, b1 = _postprocess_actions(
        raw_output,
        source_id=source_id,
        args=args,
        num_classes=len(extractor.executor.wrapper.model.names),
    )
    return FrameSource(layer_output=layer_output, raw_output=raw_output, orig_w=orig_w, orig_h=orig_h, b0=b0, b1=b1)


def _gt_boxes_for_frame(gt_by_track: Mapping[int, Any], *, orig_w: int, orig_h: int, args: argparse.Namespace) -> List[LabeledBox]:
    out: List[LabeledBox] = []
    for mot_box in gt_by_track.values():
        box = scale_xyxy(
            xywh_to_xyxy(mot_box.box_xywh),
            orig_w=orig_w,
            orig_h=orig_h,
            img_w=int(args.img_w),
            img_h=int(args.img_h),
        )
        out.append(LabeledBox(box=box, class_id=0))
    return out


def _candidate_to_scored(candidate: CandidateBox | ReviewedBox) -> ScoredBox:
    return ScoredBox(score=float(candidate.score), box=tuple(float(value) for value in candidate.box), class_id=0)


def _overlaps_any(candidate: CandidateBox, others: Sequence[CandidateBox | ReviewedBox], *, iou_thres: float) -> bool:
    return any(iou_xyxy(candidate.box, other.box) >= float(iou_thres) for other in others)


def _low_conf_local_candidates(a_b1: Sequence[CandidateBox], a_b0: Sequence[CandidateBox], *, args: argparse.Namespace) -> List[CandidateBox]:
    out: List[CandidateBox] = []
    for candidate in a_b1:
        if float(candidate.score) >= float(args.bbox_conf_thres):
            continue
        if _overlaps_any(candidate, a_b0, iou_thres=float(args.base_conflict_iou_thres)):
            continue
        out.append(candidate)
    return out


def _roi_records(candidates: Sequence[CandidateBox], layer_output: torch.Tensor, *, args: argparse.Namespace) -> List[ReIDRoi]:
    out: List[ReIDRoi] = []
    for idx, candidate in enumerate(candidates):
        roi = feature_roi_xyxy(
            layer_output,
            candidate.box,
            img_w=int(args.img_w),
            img_h=int(args.img_h),
            roi_size=int(args.roi_size),
            min_roi_size=int(args.min_roi_size),
        )
        if roi is None:
            continue
        out.append(ReIDRoi(candidate=candidate, roi=roi, local_index=idx))
    return out


def _embed_rois(model: torch.nn.Module, records: Sequence[ReIDRoi], *, device: torch.device, batch_size: int) -> np.ndarray:
    if not records:
        return np.zeros((0, 0), dtype=np.float32)
    rois = torch.stack([record.roi for record in records], dim=0).contiguous()
    return embed_tensor(model, rois, device=device, batch_size=batch_size)


def _promoted_score(local_score: float, support_score: float, similarity: float) -> float:
    return min(1.0, max(float(local_score), 0.25, float(support_score) * max(float(similarity), 0.0)))


def _box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _aspect_ratio(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) / max(max(0.0, y2 - y1), 1e-6)


def _box_diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def _edge_distance(box: Sequence[float], *, args: argparse.Namespace) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return min(x1, y1, float(args.img_w) - x2, float(args.img_h) - y2)


def _center_distance(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in box_a]
    bx1, by1, bx2, by2 = [float(value) for value in box_b]
    acx = 0.5 * (ax1 + ax2)
    acy = 0.5 * (ay1 + ay2)
    bcx = 0.5 * (bx1 + bx2)
    bcy = 0.5 * (by1 + by2)
    return math.hypot(acx - bcx, acy - bcy)


def _box_quality_pass(candidate: CandidateBox, *, min_score: float, args: argparse.Namespace) -> bool:
    if float(candidate.score) < float(min_score):
        return False
    area = _box_area(candidate.box)
    if area < float(args.quality_min_area):
        return False
    if area > float(args.quality_max_area_frac) * float(args.img_w) * float(args.img_h):
        return False
    aspect = _aspect_ratio(candidate.box)
    if aspect < float(args.quality_min_aspect) or aspect > float(args.quality_max_aspect):
        return False
    margin = float(args.quality_edge_margin)
    x1, y1, x2, y2 = [float(value) for value in candidate.box]
    if x1 <= margin or y1 <= margin or x2 >= float(args.img_w) - margin or y2 >= float(args.img_h) - margin:
        return False
    return True


def _load_promotion_calibrator(path: Path) -> PromotionCalibrator:
    with path.expanduser().open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return PromotionCalibrator(
        model_type=str(payload["model_type"]),
        feature_names=tuple(str(value) for value in payload["feature_names"]),
        mean=np.asarray(payload["mean"], dtype=np.float32),
        scale=np.asarray(payload["scale"], dtype=np.float32),
        weights=np.asarray(payload["weights"], dtype=np.float32),
        bias=float(payload["bias"]),
    )


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _calibrator_probability(calibrator: PromotionCalibrator, features: Mapping[str, float]) -> float:
    values = np.asarray([float(features.get(name, 0.0)) for name in calibrator.feature_names], dtype=np.float32)
    scaled = (values - calibrator.mean) / np.maximum(calibrator.scale, 1e-6)
    logit = float(scaled @ calibrator.weights + calibrator.bias)
    return _sigmoid(logit)


def _promotion_features(
    *,
    local_candidate: CandidateBox,
    support_candidate: CandidateBox,
    reid_similarity: float,
    reid_margin: float,
    local_quality: bool,
    support_quality: bool,
    mutual: bool,
    temporal_count: int,
    tracklet_score_after: float,
    tracklet_age: int,
    tracklet_frame_gap: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    return {
        "local_score": float(local_candidate.score),
        "support_score": float(support_candidate.score),
        "reid_similarity": float(reid_similarity),
        "reid_margin": 0.0 if not math.isfinite(float(reid_margin)) else float(reid_margin),
        "local_quality": float(bool(local_quality)),
        "support_quality": float(bool(support_quality)),
        "mutual": float(bool(mutual)),
        "temporal_count": float(temporal_count),
        "tracklet_score_after": float(tracklet_score_after),
        "tracklet_age": float(tracklet_age),
        "tracklet_frame_gap": float(tracklet_frame_gap),
        "local_area": _box_area(local_candidate.box),
        "local_aspect": _aspect_ratio(local_candidate.box),
        "local_edge_distance": _edge_distance(local_candidate.box, args=args),
        "support_area": _box_area(support_candidate.box),
        "support_aspect": _aspect_ratio(support_candidate.box),
        "support_edge_distance": _edge_distance(support_candidate.box, args=args),
    }


def _temporal_support_count(
    history: Sequence[TemporalEvent],
    *,
    frame_id: int,
    box: Sequence[float],
    args: argparse.Namespace,
) -> int:
    min_frame = int(frame_id) - max(0, int(args.temporal_window))
    count = 1
    for event in history:
        if int(event.frame_id) < min_frame or int(event.frame_id) >= int(frame_id):
            continue
        if iou_xyxy(box, event.box) >= float(args.temporal_track_iou_thres):
            count += 1
    return count


def _prune_temporal_history(
    history: Sequence[TemporalEvent],
    *,
    frame_id: int,
    args: argparse.Namespace,
) -> List[TemporalEvent]:
    min_frame = int(frame_id) - max(0, int(args.temporal_window))
    return [event for event in history if int(event.frame_id) >= min_frame]


def _prune_soft_tracklets(
    tracklets: Sequence[SoftTracklet],
    *,
    frame_id: int,
    args: argparse.Namespace,
) -> List[SoftTracklet]:
    max_gap = max(0, int(args.soft_tracklet_max_gap))
    return [tracklet for tracklet in tracklets if int(frame_id) - int(tracklet.last_frame_id) <= max_gap]


def _match_soft_tracklet(
    tracklets: Sequence[SoftTracklet],
    *,
    frame_id: int,
    box: Sequence[float],
    args: argparse.Namespace,
) -> SoftTracklet | None:
    best_tracklet: SoftTracklet | None = None
    best_score = float("-inf")
    current_diag = _box_diag(box)
    for tracklet in tracklets:
        frame_gap = int(frame_id) - int(tracklet.last_frame_id)
        if frame_gap <= 0 or frame_gap > int(args.soft_tracklet_max_gap):
            continue
        iou = iou_xyxy(box, tracklet.last_box)
        mean_diag = max(0.5 * (current_diag + _box_diag(tracklet.last_box)), 1e-6)
        max_center_dist = max(float(args.soft_tracklet_center_dist_diag_factor) * mean_diag, 1e-6)
        center_dist = _center_distance(box, tracklet.last_box)
        center_affinity = max(0.0, 1.0 - center_dist / max_center_dist)
        if iou < float(args.soft_tracklet_iou_thres) and center_dist > max_center_dist:
            continue
        match_score = iou + center_affinity
        if match_score > best_score:
            best_score = match_score
            best_tracklet = tracklet
    return best_tracklet


def _update_soft_tracklet(
    tracklets: List[SoftTracklet],
    *,
    next_tracklet_id: int,
    frame_id: int,
    box: Sequence[float],
    support_score: float,
    args: argparse.Namespace,
) -> tuple[int, float, float, int, int, List[SoftTracklet]]:
    tracklet = _match_soft_tracklet(tracklets, frame_id=frame_id, box=box, args=args)
    if tracklet is None:
        score_before = 0.0
        frame_gap = 0
        tracklet_id = int(next_tracklet_id)
        tracklet = SoftTracklet(
            tracklet_id=tracklet_id,
            last_frame_id=int(frame_id),
            last_box=tuple(float(value) for value in box),
            score=0.0,
            age=0,
        )
        tracklets.append(tracklet)
        next_tracklet_id += 1
    else:
        frame_gap = int(frame_id) - int(tracklet.last_frame_id)
        score_before = float(tracklet.score) * (float(args.soft_tracklet_decay) ** max(0, frame_gap))
        tracklet_id = int(tracklet.tracklet_id)

    score_after = float(score_before) + float(support_score)
    tracklet.last_frame_id = int(frame_id)
    tracklet.last_box = tuple(float(value) for value in box)
    tracklet.score = float(score_after)
    tracklet.age = int(tracklet.age) + 1
    return tracklet_id, score_before, score_after, int(frame_gap), int(tracklet.age), tracklets


def _dedupe_promotions(promoted: Sequence[CandidateBox], *, iou_thres: float) -> List[CandidateBox]:
    kept: List[CandidateBox] = []
    for candidate in sorted(promoted, key=lambda item: float(item.score), reverse=True):
        if _overlaps_any(candidate, kept, iou_thres=iou_thres):
            continue
        kept.append(candidate)
    return kept


def _reid_promotions(
    *,
    frame_id: int,
    mode: str,
    threshold: float,
    gate: GateConfig,
    local_candidates: Sequence[CandidateBox],
    support_candidates: Sequence[CandidateBox],
    a_layer: torch.Tensor,
    b_layer: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    temporal_history: Sequence[TemporalEvent] | None = None,
    soft_tracklets: List[SoftTracklet] | None = None,
    next_tracklet_id: int = 1,
    soft_tracklet_threshold: float | None = None,
    calibrator: PromotionCalibrator | None = None,
) -> tuple[List[CandidateBox], List[Dict[str, object]], List[TemporalEvent], List[SoftTracklet] | None, int]:
    local_records = _roi_records(local_candidates, a_layer, args=args)
    support_records = _roi_records(support_candidates, b_layer, args=args)
    if not local_records or not support_records:
        return [], [], [], soft_tracklets, next_tracklet_id
    local_emb = _embed_rois(model, local_records, device=device, batch_size=int(args.eval_batch_size))
    support_emb = _embed_rois(model, support_records, device=device, batch_size=int(args.eval_batch_size))
    scores = local_emb @ support_emb.T
    support_best_local = np.argmax(scores, axis=0) if scores.size else np.zeros((0,), dtype=np.int64)
    promoted: List[CandidateBox] = []
    support_rows: List[Dict[str, object]] = []
    temporal_events: List[TemporalEvent] = []
    for local_idx, local_record in enumerate(local_records):
        best_support_idx = int(np.argmax(scores[local_idx]))
        best_sim = float(scores[local_idx, best_support_idx])
        support_record = support_records[best_support_idx]
        sorted_scores = np.sort(scores[local_idx])
        second_best = float(sorted_scores[-2]) if sorted_scores.size >= 2 else float("-inf")
        margin = best_sim - second_best if math.isfinite(second_best) else float("inf")
        local_quality_raw = _box_quality_pass(
            local_record.candidate,
            min_score=float(args.quality_local_min_score),
            args=args,
        )
        support_quality_raw = _box_quality_pass(
            support_record.candidate,
            min_score=float(args.quality_support_min_score),
            args=args,
        )
        mutual_raw = (
            int(support_best_local[best_support_idx]) == int(local_idx)
            and margin >= float(args.mutual_min_margin)
        )
        local_quality = (not gate.use_quality) or local_quality_raw
        support_quality = (not gate.use_quality) or support_quality_raw
        mutual = (not gate.use_mutual) or mutual_raw
        temporal_count = _temporal_support_count(
            temporal_history or (),
            frame_id=frame_id,
            box=local_record.candidate.box,
            args=args,
        )
        temporal = (not gate.use_temporal) or temporal_count >= int(args.temporal_min_support)
        core_accepted = best_sim >= float(threshold) and local_quality and support_quality and mutual
        tracklet_id = ""
        tracklet_score_before = ""
        tracklet_score_after = ""
        tracklet_frame_gap = ""
        tracklet_age = ""
        soft_temporal = True
        if gate.use_soft_tracklet or gate.use_calibrator:
            if soft_tracklets is None:
                soft_tracklets = []
            tracklet_id_int, score_before, score_after, frame_gap, age, soft_tracklets = _update_soft_tracklet(
                soft_tracklets,
                next_tracklet_id=int(next_tracklet_id),
                frame_id=frame_id,
                box=local_record.candidate.box,
                support_score=best_sim,
                args=args,
            )
            if int(tracklet_id_int) >= int(next_tracklet_id):
                next_tracklet_id = int(tracklet_id_int) + 1
            tracklet_id = int(tracklet_id_int)
            tracklet_score_before = fmt_float(score_before)
            tracklet_score_after = fmt_float(score_after)
            tracklet_frame_gap = int(frame_gap)
            tracklet_age = int(age)
            if gate.use_soft_tracklet:
                soft_temporal = score_after >= float(soft_tracklet_threshold if soft_tracklet_threshold is not None else 0.0)
        calibrator_prob = ""
        if gate.use_calibrator:
            if calibrator is None:
                raise RuntimeError("Calibrator gate requested without a loaded calibrator")
            features = _promotion_features(
                local_candidate=local_record.candidate,
                support_candidate=support_record.candidate,
                reid_similarity=best_sim,
                reid_margin=margin,
                local_quality=local_quality_raw,
                support_quality=support_quality_raw,
                mutual=mutual_raw,
                temporal_count=temporal_count,
                tracklet_score_after=0.0 if tracklet_score_after == "" else float(tracklet_score_after),
                tracklet_age=0 if tracklet_age == "" else int(tracklet_age),
                tracklet_frame_gap=0 if tracklet_frame_gap == "" else int(tracklet_frame_gap),
                args=args,
            )
            prob = _calibrator_probability(calibrator, features)
            calibrator_prob = fmt_float(prob)
            accepted = prob >= float(threshold)
        else:
            accepted = core_accepted and temporal and soft_temporal
        if accepted or core_accepted:
            temporal_events.append(
                TemporalEvent(
                    frame_id=frame_id,
                    box=tuple(float(value) for value in local_record.candidate.box),
                    similarity=best_sim,
                )
            )
        support_rows.append(
            {
                "frame_id": frame_id,
                "mode": gate.mode,
                "threshold": fmt_float(float(threshold)),
                "local_index": local_record.local_index,
                "support_index": support_record.local_index,
                "local_score": fmt_float(float(local_record.candidate.score)),
                "support_score": fmt_float(float(support_record.candidate.score)),
                "reid_similarity": fmt_float(best_sim),
                "reid_margin": fmt_float(margin),
                "local_quality": int(local_quality),
                "support_quality": int(support_quality),
                "mutual": int(mutual),
                "temporal_count": int(temporal_count),
                "temporal": int(temporal),
                "tracklet_id": tracklet_id,
                "tracklet_score_before": tracklet_score_before,
                "tracklet_score_after": tracklet_score_after,
                "tracklet_frame_gap": tracklet_frame_gap,
                "tracklet_age": tracklet_age,
                "soft_temporal": int(soft_temporal),
                "calibrator_probability": calibrator_prob,
                "accepted": int(accepted),
                "local_box": ",".join(fmt_float(float(value)) for value in local_record.candidate.box),
                "support_box": ",".join(fmt_float(float(value)) for value in support_record.candidate.box),
            }
        )
        if not accepted:
            continue
        promoted.append(
            CandidateBox(
                box=local_record.candidate.box,
                score=_promoted_score(local_record.candidate.score, support_record.candidate.score, best_sim),
                class_id=int(local_record.candidate.class_id),
                source_id=local_record.candidate.source_id,
            )
        )
    return (
        _dedupe_promotions(promoted, iou_thres=float(args.promote_nms_iou_thres)),
        support_rows,
        temporal_events,
        soft_tracklets,
        next_tracklet_id,
    )


def _metrics_to_row(action_id: str, threshold: float | None, counts: Dict[str, int], extra: Mapping[str, object]) -> Dict[str, object]:
    precision = counts["tp"] / (counts["tp"] + counts["fp"]) if (counts["tp"] + counts["fp"]) else 0.0
    recall = counts["tp"] / (counts["tp"] + counts["fn"]) if (counts["tp"] + counts["fn"]) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    small_recall = counts["tp_small"] / (counts["tp_small"] + counts["fn_small"]) if (counts["tp_small"] + counts["fn_small"]) else 0.0
    row: Dict[str, object] = {
        "action_id": action_id,
        "threshold": "" if threshold is None else fmt_float(float(threshold)),
        "n_gt": counts["n_gt"],
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        "precision": fmt_float(precision),
        "recall": fmt_float(recall),
        "f1": fmt_float(f1),
        "n_gt_small": counts["n_gt_small"],
        "tp_small": counts["tp_small"],
        "fn_small": counts["fn_small"],
        "small_recall": fmt_float(small_recall),
    }
    row.update(extra)
    return row


def _empty_counts() -> Dict[str, int]:
    return {"n_gt": 0, "tp": 0, "fp": 0, "fn": 0, "n_gt_small": 0, "tp_small": 0, "fn_small": 0}


def _update_counts(counts: Dict[str, int], gt_boxes: Sequence[LabeledBox], pred_boxes: Sequence[ScoredBox], *, args: argparse.Namespace) -> None:
    metrics = compute_count_metrics(
        gt_boxes,
        pred_boxes,
        image_width=int(args.img_w),
        image_height=int(args.img_h),
        iou_thres=float(args.eval_iou_thres),
        score_thres=0.0,
        require_class_match=False,
    )
    overall = metrics["overall"]
    small = metrics["small"]
    counts["n_gt"] += int(overall.n_gt)
    counts["tp"] += int(overall.tp)
    counts["fp"] += int(overall.fp)
    counts["fn"] += int(overall.fn)
    counts["n_gt_small"] += int(small.n_gt)
    counts["tp_small"] += int(small.tp)
    counts["fn_small"] += int(small.fn)


def _payload_bytes(candidates: Sequence[CandidateBox | ReviewedBox]) -> int:
    return len(candidates_to_json(candidates).encode("utf-8"))


def _gate_configs(prefix: str, *, enhanced: bool, soft_tracklet: bool, learned_calibrator: bool) -> List[GateConfig]:
    base = [GateConfig(suffix="", mode=prefix, use_quality=False, use_mutual=False, use_temporal=False)]
    if not enhanced:
        gates = base
    else:
        gates = base + [
            GateConfig(suffix="_Q", mode=f"{prefix}_Q", use_quality=True, use_mutual=False, use_temporal=False),
            GateConfig(suffix="_QM", mode=f"{prefix}_QM", use_quality=True, use_mutual=True, use_temporal=False),
            GateConfig(suffix="_QMT", mode=f"{prefix}_QMT", use_quality=True, use_mutual=True, use_temporal=True),
        ]
        if soft_tracklet:
            gates.append(
                GateConfig(
                    suffix="_QMS",
                    mode=f"{prefix}_QMS",
                    use_quality=True,
                    use_mutual=True,
                    use_temporal=False,
                    use_soft_tracklet=True,
                )
            )
    if learned_calibrator:
        gates.append(
            GateConfig(
                suffix="_CAL_LOGREG",
                mode=f"{prefix}_CAL_LOGREG",
                use_quality=False,
                use_mutual=False,
                use_temporal=False,
                use_calibrator=True,
            )
        )
    return gates


def _action_id(mode: str, reid_threshold: float, soft_tracklet_threshold: float | None = None) -> str:
    if soft_tracklet_threshold is None:
        return f"{mode}@{float(reid_threshold):.2f}"
    return f"{mode}@{float(reid_threshold):.2f}_s{float(soft_tracklet_threshold):.2f}"


def _calibrator_action_id(mode: str, probability_threshold: float) -> str:
    return f"{mode}@p{float(probability_threshold):.2f}"


def _parse_action_thresholds(action_id: str) -> tuple[float | None, float | None]:
    if "@" not in action_id:
        return None, None
    value = action_id.rsplit("@", 1)[1]
    if value.startswith("p"):
        return float(value[1:]), None
    if "_s" not in value:
        return float(value), None
    reid_value, soft_value = value.split("_s", 1)
    return float(reid_value), float(soft_value)


def _finalize_support_rows(
    rows: Sequence[Dict[str, object]],
    *,
    action_id: str,
    soft_tracklet_threshold: float | None,
    extras: Dict[str, float],
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for row in rows:
        item = dict(row)
        item["action_id"] = action_id
        item["tracklet_score_threshold"] = "" if soft_tracklet_threshold is None else fmt_float(float(soft_tracklet_threshold))
        score_after = item.get("tracklet_score_after", "")
        tracklet_age = item.get("tracklet_age", "")
        if score_after != "":
            extras["tracklet_score_sum"] += float(score_after)
            extras["tracklet_row_count"] += 1
        if tracklet_age != "":
            extras["tracklet_age_sum"] += float(tracklet_age)
        out.append(item)
    return out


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

    b3_gates = _gate_configs(
        "REID_B3_TUNED",
        enhanced=bool(args.enhanced_gates),
        soft_tracklet=bool(args.soft_tracklet_gates),
        learned_calibrator=bool(args.learned_calibrator_gates),
    )
    b2_gates = _gate_configs(
        "REID_B2_RECALL",
        enhanced=bool(args.enhanced_gates),
        soft_tracklet=bool(args.soft_tracklet_gates),
        learned_calibrator=bool(args.learned_calibrator_gates),
    )
    calibrator = None
    if args.learned_calibrator_gates:
        if args.calibrator_checkpoint is None:
            raise RuntimeError("--learned-calibrator-gates requires --calibrator-checkpoint")
        calibrator = _load_promotion_calibrator(args.calibrator_checkpoint)
    actions = ["B0_BASE", "B1_LOCAL_LOWCONF", "IMAGE_B2_BASELINE", "IMAGE_B3_BASELINE"]
    for gate in b3_gates:
        if gate.use_calibrator:
            for threshold in args.calibrator_thresholds:
                actions.append(_calibrator_action_id(gate.mode, float(threshold)))
        else:
            for threshold in args.b3_reid_thresholds:
                if gate.use_soft_tracklet:
                    for soft_threshold in args.soft_tracklet_thresholds:
                        actions.append(_action_id(gate.mode, float(threshold), float(soft_threshold)))
                else:
                    actions.append(_action_id(gate.mode, float(threshold)))
    for gate in b2_gates:
        if gate.use_calibrator:
            for threshold in args.calibrator_thresholds:
                actions.append(_calibrator_action_id(gate.mode, float(threshold)))
        else:
            for threshold in args.b2_reid_thresholds:
                if gate.use_soft_tracklet:
                    for soft_threshold in args.soft_tracklet_thresholds:
                        actions.append(_action_id(gate.mode, float(threshold), float(soft_threshold)))
                else:
                    actions.append(_action_id(gate.mode, float(threshold)))
    counts_by_action = {action: _empty_counts() for action in actions}
    extras_by_action: Dict[str, Dict[str, float]] = {
        action: {
            "frames": 0,
            "pred_count": 0,
            "promoted_count": 0,
            "support_pair_count": 0,
            "payload_bytes": 0,
            "tracklet_score_sum": 0.0,
            "tracklet_age_sum": 0.0,
            "tracklet_row_count": 0,
        }
        for action in actions
    }
    detail_rows: List[Dict[str, object]] = []
    support_rows: List[Dict[str, object]] = []
    temporal_histories: Dict[str, List[TemporalEvent]] = defaultdict(list)
    soft_tracklets_by_action: Dict[str, List[SoftTracklet]] = defaultdict(list)
    next_tracklet_id_by_action: Dict[str, int] = defaultdict(lambda: 1)

    for frame_id in frame_ids:
        source_a = _extract_frame_source(extractor, image_path=images_a[frame_id], source_id=str(args.source_a_id), args=args)
        source_b = _extract_frame_source(extractor, image_path=images_b[frame_id], source_id=str(args.source_b_id), args=args)
        gt_boxes = _gt_boxes_for_frame(gt_a.get(frame_id, {}), orig_w=source_a.orig_w, orig_h=source_a.orig_h, args=args)
        local_low = _low_conf_local_candidates(source_a.b1, source_a.b0, args=args)

        image_b2 = review_candidates(
            tuple(source_a.b1) + tuple(source_b.b1),
            cluster_iou_thres=float(args.image_cluster_iou_thres),
            center_dist_diag_factor=float(args.image_center_dist_diag_factor),
            final_score_thres=float(args.image_review_final_score_thres),
            multi_source_score_thres=float(args.image_review_multi_source_score_thres),
            min_support_sources=int(args.image_review_min_support_sources),
            support_bonus_per_extra_source=float(args.image_support_bonus_per_extra_source),
        )
        image_b3 = augment_candidates(
            source_a.b0,
            tuple(source_a.b1) + tuple(source_b.b1),
            cluster_iou_thres=float(args.image_cluster_iou_thres),
            center_dist_diag_factor=float(args.image_center_dist_diag_factor),
            multi_source_score_thres=float(args.image_review_multi_source_score_thres),
            min_support_sources=int(args.image_review_min_support_sources),
            support_bonus_per_extra_source=float(args.image_support_bonus_per_extra_source),
            conflict_iou_thres=float(args.base_conflict_iou_thres),
        )

        frame_outputs: Dict[str, tuple[Sequence[CandidateBox | ReviewedBox], int, int]] = {
            "B0_BASE": (source_a.b0, 0, 0),
            "B1_LOCAL_LOWCONF": (source_a.b1, 0, 0),
            "IMAGE_B2_BASELINE": (image_b2, 0, 0),
            "IMAGE_B3_BASELINE": (image_b3, max(0, len(image_b3) - len(source_a.b0)), 0),
        }

        for gate in b3_gates:
            thresholds = args.calibrator_thresholds if gate.use_calibrator else args.b3_reid_thresholds
            for threshold in thresholds:
                soft_thresholds: Sequence[float | None] = args.soft_tracklet_thresholds if gate.use_soft_tracklet else [None]
                for soft_threshold in soft_thresholds:
                    action = (
                        _calibrator_action_id(gate.mode, float(threshold))
                        if gate.use_calibrator
                        else _action_id(gate.mode, float(threshold), None if soft_threshold is None else float(soft_threshold))
                    )
                    temporal_histories[action] = _prune_temporal_history(
                        temporal_histories[action],
                        frame_id=frame_id,
                        args=args,
                    )
                    if gate.use_soft_tracklet or gate.use_calibrator:
                        soft_tracklets_by_action[action] = _prune_soft_tracklets(
                            soft_tracklets_by_action[action],
                            frame_id=frame_id,
                            args=args,
                        )
                    promoted, rows, temporal_events, soft_tracklets, next_tracklet_id = _reid_promotions(
                        frame_id=frame_id,
                        mode=gate.mode,
                        threshold=float(threshold),
                        gate=gate,
                        local_candidates=local_low,
                        support_candidates=source_b.b0,
                        a_layer=source_a.layer_output,
                        b_layer=source_b.layer_output,
                        model=reid_model,
                        device=device,
                        args=args,
                        temporal_history=temporal_histories[action],
                        soft_tracklets=soft_tracklets_by_action[action] if (gate.use_soft_tracklet or gate.use_calibrator) else None,
                        next_tracklet_id=int(next_tracklet_id_by_action[action]),
                        soft_tracklet_threshold=None if soft_threshold is None else float(soft_threshold),
                        calibrator=calibrator,
                    )
                    if (gate.use_soft_tracklet or gate.use_calibrator) and soft_tracklets is not None:
                        soft_tracklets_by_action[action] = soft_tracklets
                        next_tracklet_id_by_action[action] = int(next_tracklet_id)
                    temporal_histories[action].extend(temporal_events)
                    rows = _finalize_support_rows(
                        rows,
                        action_id=action,
                        soft_tracklet_threshold=None if soft_threshold is None else float(soft_threshold),
                        extras=extras_by_action[action],
                    )
                    support_rows.extend(rows)
                    merged = sorted(list(source_a.b0) + promoted, key=lambda item: float(item.score), reverse=True)
                    frame_outputs[action] = (merged, len(promoted), len(rows))

        support_b2 = list(source_b.b0)
        seen_boxes = {tuple(item.box) for item in support_b2}
        for candidate in source_b.b1:
            if tuple(candidate.box) in seen_boxes:
                continue
            support_b2.append(candidate)
        for gate in b2_gates:
            thresholds = args.calibrator_thresholds if gate.use_calibrator else args.b2_reid_thresholds
            for threshold in thresholds:
                soft_thresholds = args.soft_tracklet_thresholds if gate.use_soft_tracklet else [None]
                for soft_threshold in soft_thresholds:
                    action = (
                        _calibrator_action_id(gate.mode, float(threshold))
                        if gate.use_calibrator
                        else _action_id(gate.mode, float(threshold), None if soft_threshold is None else float(soft_threshold))
                    )
                    temporal_histories[action] = _prune_temporal_history(
                        temporal_histories[action],
                        frame_id=frame_id,
                        args=args,
                    )
                    if gate.use_soft_tracklet or gate.use_calibrator:
                        soft_tracklets_by_action[action] = _prune_soft_tracklets(
                            soft_tracklets_by_action[action],
                            frame_id=frame_id,
                            args=args,
                        )
                    promoted, rows, temporal_events, soft_tracklets, next_tracklet_id = _reid_promotions(
                        frame_id=frame_id,
                        mode=gate.mode,
                        threshold=float(threshold),
                        gate=gate,
                        local_candidates=local_low,
                        support_candidates=support_b2,
                        a_layer=source_a.layer_output,
                        b_layer=source_b.layer_output,
                        model=reid_model,
                        device=device,
                        args=args,
                        temporal_history=temporal_histories[action],
                        soft_tracklets=soft_tracklets_by_action[action] if (gate.use_soft_tracklet or gate.use_calibrator) else None,
                        next_tracklet_id=int(next_tracklet_id_by_action[action]),
                        soft_tracklet_threshold=None if soft_threshold is None else float(soft_threshold),
                        calibrator=calibrator,
                    )
                    if (gate.use_soft_tracklet or gate.use_calibrator) and soft_tracklets is not None:
                        soft_tracklets_by_action[action] = soft_tracklets
                        next_tracklet_id_by_action[action] = int(next_tracklet_id)
                    temporal_histories[action].extend(temporal_events)
                    rows = _finalize_support_rows(
                        rows,
                        action_id=action,
                        soft_tracklet_threshold=None if soft_threshold is None else float(soft_threshold),
                        extras=extras_by_action[action],
                    )
                    support_rows.extend(rows)
                    merged = sorted(list(source_a.b0) + promoted, key=lambda item: float(item.score), reverse=True)
                    frame_outputs[action] = (merged, len(promoted), len(rows))

        for action, (candidates, promoted_count, support_count) in frame_outputs.items():
            scored = [_candidate_to_scored(item) for item in candidates]
            _update_counts(counts_by_action[action], gt_boxes, scored, args=args)
            extras_by_action[action]["frames"] += 1
            extras_by_action[action]["pred_count"] += len(candidates)
            extras_by_action[action]["promoted_count"] += promoted_count
            extras_by_action[action]["support_pair_count"] += support_count
            payload = _payload_bytes(candidates)
            extras_by_action[action]["payload_bytes"] += payload
            detail_rows.append(
                {
                    "frame_id": frame_id,
                    "action_id": action,
                    "n_gt": len(gt_boxes),
                    "n_pred": len(candidates),
                    "promoted_count": promoted_count,
                    "support_pair_count": support_count,
                    "payload_bytes": payload,
                    "detections_json": candidates_to_json(candidates),
                }
            )
        if frame_id % 50 == 0:
            print(f"processed_frame={frame_id}")

    summary_rows: List[Dict[str, object]] = []
    for action in actions:
        threshold, soft_threshold = _parse_action_thresholds(action)
        extra = extras_by_action[action]
        frames = max(int(extra["frames"]), 1)
        tracklet_rows = max(int(extra["tracklet_row_count"]), 1)
        summary_rows.append(
            _metrics_to_row(
                action,
                threshold,
                counts_by_action[action],
                {
                    "frames": int(extra["frames"]),
                    "mean_pred_count": fmt_float(float(extra["pred_count"]) / frames),
                    "mean_promoted_count": fmt_float(float(extra["promoted_count"]) / frames),
                    "mean_support_pair_count": fmt_float(float(extra["support_pair_count"]) / frames),
                    "mean_payload_bytes": fmt_float(float(extra["payload_bytes"]) / frames),
                    "tracklet_score_threshold": "" if soft_threshold is None else fmt_float(float(soft_threshold)),
                    "mean_tracklet_score": "" if int(extra["tracklet_row_count"]) == 0 else fmt_float(float(extra["tracklet_score_sum"]) / tracklet_rows),
                    "mean_tracklet_age": "" if int(extra["tracklet_row_count"]) == 0 else fmt_float(float(extra["tracklet_age_sum"]) / tracklet_rows),
                },
            )
        )

    metadata_rows = [
        {"key": "source_a_id", "value": args.source_a_id},
        {"key": "source_b_id", "value": args.source_b_id},
        {"key": "weights", "value": str(args.weights)},
        {"key": "head_checkpoint", "value": str(args.head_checkpoint)},
        {"key": "frame_range", "value": f"{args.frame_start}-{args.frame_end}"},
        {"key": "layer", "value": int(args.layer)},
        {"key": "roi_size", "value": int(args.roi_size)},
        {"key": "bbox_conf_thres", "value": float(args.bbox_conf_thres)},
        {"key": "proposal_conf_thres", "value": float(args.proposal_conf_thres)},
        {"key": "enhanced_gates", "value": int(bool(args.enhanced_gates))},
        {"key": "quality_local_min_score", "value": float(args.quality_local_min_score)},
        {"key": "quality_support_min_score", "value": float(args.quality_support_min_score)},
        {"key": "quality_min_area", "value": float(args.quality_min_area)},
        {"key": "quality_max_area_frac", "value": float(args.quality_max_area_frac)},
        {"key": "mutual_min_margin", "value": float(args.mutual_min_margin)},
        {"key": "temporal_window", "value": int(args.temporal_window)},
        {"key": "temporal_min_support", "value": int(args.temporal_min_support)},
        {"key": "temporal_track_iou_thres", "value": float(args.temporal_track_iou_thres)},
        {"key": "soft_tracklet_gates", "value": int(bool(args.soft_tracklet_gates))},
        {"key": "soft_tracklet_thresholds", "value": " ".join(fmt_float(float(value)) for value in args.soft_tracklet_thresholds)},
        {"key": "soft_tracklet_decay", "value": float(args.soft_tracklet_decay)},
        {"key": "soft_tracklet_max_gap", "value": int(args.soft_tracklet_max_gap)},
        {"key": "soft_tracklet_iou_thres", "value": float(args.soft_tracklet_iou_thres)},
        {"key": "soft_tracklet_center_dist_diag_factor", "value": float(args.soft_tracklet_center_dist_diag_factor)},
        {"key": "learned_calibrator_gates", "value": int(bool(args.learned_calibrator_gates))},
        {"key": "calibrator_checkpoint", "value": "" if args.calibrator_checkpoint is None else str(args.calibrator_checkpoint)},
        {"key": "calibrator_thresholds", "value": " ".join(fmt_float(float(value)) for value in args.calibrator_thresholds)},
        {"key": "device", "value": str(args.device)},
    ]
    write_csv(output_dir / "run_metadata.csv", metadata_rows, ["key", "value"])
    write_csv(
        output_dir / "reid_gated_fusion_summary.csv",
        summary_rows,
        [
            "action_id",
            "threshold",
            "frames",
            "n_gt",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "n_gt_small",
            "tp_small",
            "fn_small",
            "small_recall",
            "mean_pred_count",
            "mean_promoted_count",
            "mean_support_pair_count",
            "mean_payload_bytes",
            "tracklet_score_threshold",
            "mean_tracklet_score",
            "mean_tracklet_age",
        ],
    )
    write_csv(
        output_dir / "reid_gated_fusion_detail.csv",
        detail_rows,
        ["frame_id", "action_id", "n_gt", "n_pred", "promoted_count", "support_pair_count", "payload_bytes", "detections_json"],
    )
    write_csv(
        output_dir / "reid_support_pairs.csv",
        support_rows,
        [
            "frame_id",
            "action_id",
            "mode",
            "threshold",
            "tracklet_score_threshold",
            "local_index",
            "support_index",
            "local_score",
            "support_score",
            "reid_similarity",
            "reid_margin",
            "local_quality",
            "support_quality",
            "mutual",
            "temporal_count",
            "temporal",
            "tracklet_id",
            "tracklet_score_before",
            "tracklet_score_after",
            "tracklet_frame_gap",
            "tracklet_age",
            "soft_temporal",
            "calibrator_probability",
            "accepted",
            "local_box",
            "support_box",
        ],
    )

    print("=" * 96)
    print(f"saved: {output_dir / 'reid_gated_fusion_summary.csv'}")
    for row in summary_rows:
        print(
            f"{row['action_id']}: precision={row['precision']} recall={row['recall']} "
            f"f1={row['f1']} promoted={row['mean_promoted_count']}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
