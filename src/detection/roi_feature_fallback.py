from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F

from compression.feature_codec_v3 import compress_feature, cosine_similarity_score, decompress_feature
from detection.backend_review import (
    CandidateBox,
    CropTransform,
    ReviewedBox,
    _overlaps_any_base,
    box_area,
    iou_xyxy,
    review_candidates,
)


@dataclass(frozen=True)
class RoiSourceFeatureRecord:
    source_id: str
    payload: Mapping[int, Any]
    transform: CropTransform
    prefix_ms_sender: float


@dataclass(frozen=True)
class RoiFallbackResult:
    merged_candidates: Tuple[CandidateBox | ReviewedBox, ...]
    roi_payload_bytes: int
    roi_request_count: int
    roi_source_packet_count: int
    reviewed_uncertain_count: int
    kept_uncertain_count: int
    dropped_uncertain_count: int
    rescued_candidate_count: int
    suppressed_duplicate_count: int
    mean_feature_similarity: float | None
    mean_base_similarity: float | None


def _best_feature_tensor(payload: Mapping[int, Any]) -> torch.Tensor | None:
    best: torch.Tensor | None = None
    best_area = -1
    best_layer = 10**9
    for layer_id, value in payload.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.ndim < 4:
            continue
        height = int(value.shape[-2])
        width = int(value.shape[-1])
        area = height * width
        if area > best_area or (area == best_area and int(layer_id) < best_layer):
            best = value
            best_area = area
            best_layer = int(layer_id)
    return best


def _map_base_box_to_view(box: Sequence[float], transform: CropTransform) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in box]
    cx1, cy1, cx2, cy2 = transform.crop_xyxy
    crop_w = max(float(cx2) - float(cx1), 1.0)
    crop_h = max(float(cy2) - float(cy1), 1.0)
    sx = max(float(transform.view_width), 1.0) / crop_w
    sy = max(float(transform.view_height), 1.0) / crop_h
    vx1 = (x1 - float(cx1)) * sx
    vy1 = (y1 - float(cy1)) * sy
    vx2 = (x2 - float(cx1)) * sx
    vy2 = (y2 - float(cy1)) * sy
    vx1 = min(max(vx1, 0.0), float(transform.view_width))
    vy1 = min(max(vy1, 0.0), float(transform.view_height))
    vx2 = min(max(vx2, 0.0), float(transform.view_width))
    vy2 = min(max(vy2, 0.0), float(transform.view_height))
    if vx2 <= vx1 or vy2 <= vy1:
        return None
    return vx1, vy1, vx2, vy2


def _extract_roi_feature(
    feature_tensor: torch.Tensor,
    *,
    base_box_xyxy: Sequence[float],
    transform: CropTransform,
    pool_size: int,
) -> torch.Tensor | None:
    if feature_tensor.ndim != 4 or int(feature_tensor.shape[0]) != 1:
        return None
    view_box = _map_base_box_to_view(base_box_xyxy, transform)
    if view_box is None:
        return None

    vx1, vy1, vx2, vy2 = view_box
    feat_h = int(feature_tensor.shape[-2])
    feat_w = int(feature_tensor.shape[-1])
    fx1 = int(math.floor(vx1 / max(float(transform.view_width), 1.0) * feat_w))
    fy1 = int(math.floor(vy1 / max(float(transform.view_height), 1.0) * feat_h))
    fx2 = int(math.ceil(vx2 / max(float(transform.view_width), 1.0) * feat_w))
    fy2 = int(math.ceil(vy2 / max(float(transform.view_height), 1.0) * feat_h))
    fx1 = max(0, min(fx1, feat_w - 1))
    fy1 = max(0, min(fy1, feat_h - 1))
    fx2 = max(fx1 + 1, min(fx2, feat_w))
    fy2 = max(fy1 + 1, min(fy2, feat_h))
    roi = feature_tensor[:, :, fy1:fy2, fx1:fx2]
    if roi.numel() == 0:
        return None
    return F.adaptive_avg_pool2d(roi, output_size=(pool_size, pool_size))


def _mean_pairwise_similarity(features: Sequence[torch.Tensor]) -> float | None:
    if len(features) < 2:
        return None
    values = []
    for idx in range(len(features)):
        for jdx in range(idx + 1, len(features)):
            values.append(cosine_similarity_score(features[idx], features[jdx]))
    if not values:
        return None
    return float(sum(values) / len(values))


def _mean_feature(features: Sequence[torch.Tensor]) -> torch.Tensor | None:
    if not features:
        return None
    if len(features) == 1:
        return features[0]
    stacked = torch.stack([item.detach().to(dtype=torch.float32, device="cpu") for item in features], dim=0)
    return stacked.mean(dim=0)


def _is_uncertain_candidate(
    candidate: ReviewedBox,
    *,
    image_width: int,
    image_height: int,
    trigger_score_min: float,
    trigger_score_max: float,
    trigger_max_area_ratio: float,
    min_support_sources: int,
) -> bool:
    if int(candidate.support_count) <= int(min_support_sources):
        pass
    else:
        return False
    score = float(candidate.score)
    if score < trigger_score_min or score > trigger_score_max:
        return False
    area_ratio = box_area(candidate.box) / max(float(image_width * image_height), 1.0)
    return area_ratio <= trigger_max_area_ratio


def _same_class_base_candidates(
    candidate: ReviewedBox,
    base_candidates: Sequence[CandidateBox],
) -> Tuple[CandidateBox, ...]:
    return tuple(base for base in base_candidates if int(base.class_id) == int(candidate.class_id))


def _max_base_iou(
    candidate: ReviewedBox,
    base_candidates: Sequence[CandidateBox],
) -> float:
    same_class = _same_class_base_candidates(candidate, base_candidates)
    if not same_class:
        return 0.0
    return max(iou_xyxy(candidate.box, base.box) for base in same_class)


def _extract_record_roi_feature(
    record: RoiSourceFeatureRecord,
    *,
    base_box_xyxy: Sequence[float],
    pool_size: int,
    feature_codec_mode: str,
) -> tuple[torch.Tensor | None, int]:
    feature_tensor = _best_feature_tensor(record.payload)
    if feature_tensor is None:
        return None, 0
    roi_feature = _extract_roi_feature(
        feature_tensor,
        base_box_xyxy=base_box_xyxy,
        transform=record.transform,
        pool_size=pool_size,
    )
    if roi_feature is None:
        return None, 0
    comp_obj, nbytes = compress_feature(roi_feature, mode=feature_codec_mode)
    reconstructed = decompress_feature(comp_obj, mode=feature_codec_mode, device="cpu")
    return reconstructed, int(nbytes)


def _mean_candidate_to_base_similarity(
    candidate_feature: torch.Tensor,
    candidate: ReviewedBox,
    *,
    base_candidates: Sequence[CandidateBox],
    identity_record: RoiSourceFeatureRecord | None,
    pool_size: int,
    feature_codec_mode: str,
    overlap_iou_gate: float,
) -> tuple[float | None, int, int]:
    if identity_record is None:
        return None, 0, 0
    sims = []
    roi_payload_bytes = 0
    packet_count = 0
    for base in _same_class_base_candidates(candidate, base_candidates):
        if iou_xyxy(candidate.box, base.box) < overlap_iou_gate:
            continue
        base_feature, nbytes = _extract_record_roi_feature(
            identity_record,
            base_box_xyxy=base.box,
            pool_size=pool_size,
            feature_codec_mode=feature_codec_mode,
        )
        if base_feature is None:
            continue
        roi_payload_bytes += int(nbytes)
        packet_count += 1
        sims.append(cosine_similarity_score(candidate_feature, base_feature))
    if not sims:
        return None, roi_payload_bytes, packet_count
    return float(sum(sims) / len(sims)), roi_payload_bytes, packet_count


def _candidate_refined_score(
    candidate: ReviewedBox,
    *,
    mean_feature_similarity: float | None,
    base_similarity: float | None,
    image_width: int,
    image_height: int,
    min_support_sources: int,
    geom_weight: float,
    feature_weight: float,
    feature_score_boost: float,
    support_score_boost_per_extra_source: float,
    small_box_score_boost: float,
    duplicate_penalty: float,
) -> float:
    score = float(candidate.score)
    if mean_feature_similarity is not None:
        sim01 = 0.5 * (float(mean_feature_similarity) + 1.0)
        score = geom_weight * score + feature_weight * sim01
        score += feature_score_boost * max(0.0, sim01 - 0.5)
    if candidate.support_count > min_support_sources:
        score += support_score_boost_per_extra_source * float(candidate.support_count - min_support_sources)
    area_ratio = box_area(candidate.box) / max(float(image_width * image_height), 1.0)
    if area_ratio <= 0.01:
        score += small_box_score_boost
    if base_similarity is not None:
        base_sim01 = 0.5 * (float(base_similarity) + 1.0)
        score -= duplicate_penalty * max(0.0, base_sim01 - 0.5)
    return min(max(score, 0.0), 1.0)


def _should_review_with_roi(
    candidate: ReviewedBox,
    *,
    b3_keep: bool,
    max_base_iou: float,
    image_width: int,
    image_height: int,
    min_support_sources: int,
    trigger_score_min: float,
    trigger_score_max: float,
    trigger_max_area_ratio: float,
    rescue_score_min: float,
    duplicate_overlap_iou: float,
) -> bool:
    area_ratio = box_area(candidate.box) / max(float(image_width * image_height), 1.0)
    score = float(candidate.score)
    if b3_keep:
        if candidate.support_count == min_support_sources:
            return True
        if trigger_score_min <= score <= trigger_score_max:
            return True
        if area_ratio <= trigger_max_area_ratio:
            return True
        if max_base_iou >= duplicate_overlap_iou:
            return True
        return False
    if candidate.support_count < min_support_sources:
        return False
    if score < rescue_score_min or score >= trigger_score_min:
        return False
    if area_ratio > max(trigger_max_area_ratio, 0.02):
        return False
    return True


def roi_feature_fallback_candidates(
    base_candidates: Sequence[CandidateBox],
    proposal_candidates: Sequence[CandidateBox],
    *,
    source_feature_records: Mapping[str, RoiSourceFeatureRecord],
    image_width: int,
    image_height: int,
    cluster_iou_thres: float,
    center_dist_diag_factor: float,
    multi_source_score_thres: float,
    min_support_sources: int,
    support_bonus_per_extra_source: float,
    conflict_iou_thres: float,
    trigger_score_min: float,
    trigger_score_max: float,
    trigger_max_area_ratio: float,
    feature_codec_mode: str,
    pool_size: int,
    geom_weight: float,
    feature_weight: float,
    accept_score_thres: float,
    max_requests_per_image: int,
    rescue_score_min: float,
    rescue_accept_score_thres: float,
    rescue_min_feature_similarity: float,
    duplicate_overlap_iou: float,
    duplicate_base_similarity_thres: float,
    duplicate_max_candidate_score: float,
    feature_score_boost: float,
    support_score_boost_per_extra_source: float,
    small_box_score_boost: float,
    duplicate_score_penalty: float,
) -> RoiFallbackResult:
    reviewed = review_candidates(
        proposal_candidates,
        cluster_iou_thres=cluster_iou_thres,
        center_dist_diag_factor=center_dist_diag_factor,
        final_score_thres=1.01,
        multi_source_score_thres=multi_source_score_thres,
        min_support_sources=min_support_sources,
        support_bonus_per_extra_source=support_bonus_per_extra_source,
    )

    additions = []
    roi_payload_bytes = 0
    roi_request_count = 0
    roi_source_packet_count = 0
    reviewed_uncertain_count = 0
    kept_uncertain_count = 0
    dropped_uncertain_count = 0
    rescued_candidate_count = 0
    suppressed_duplicate_count = 0
    feature_sims = []
    base_sims = []
    identity_record = source_feature_records.get("uav_identity")

    for candidate in reviewed:
        max_base_iou = _max_base_iou(candidate, base_candidates)
        b3_keep = (
            candidate.support_count >= min_support_sources
            and candidate.score >= multi_source_score_thres
            and not _overlaps_any_base(candidate, base_candidates, conflict_iou_thres=conflict_iou_thres)
        )
        rescue_eligible = (
            candidate.support_count >= min_support_sources
            and candidate.score >= rescue_score_min
            and candidate.score < multi_source_score_thres
            and max_base_iou < conflict_iou_thres
        )
        if not b3_keep and not rescue_eligible:
            continue

        should_review = _should_review_with_roi(
            candidate,
            b3_keep=b3_keep,
            max_base_iou=max_base_iou,
            image_width=image_width,
            image_height=image_height,
            min_support_sources=min_support_sources,
            trigger_score_min=trigger_score_min,
            trigger_score_max=trigger_score_max,
            trigger_max_area_ratio=trigger_max_area_ratio,
            rescue_score_min=rescue_score_min,
            duplicate_overlap_iou=duplicate_overlap_iou,
        )

        if not should_review:
            if b3_keep:
                additions.append(candidate)
            continue

        reviewed_uncertain_count += 1
        if roi_request_count >= max_requests_per_image:
            additions.append(candidate)
            continue

        reconstructed_features = []
        packet_count_before = roi_source_packet_count
        for source_id in candidate.source_ids:
            record = source_feature_records.get(str(source_id))
            if record is None:
                continue
            roi_feature, nbytes = _extract_record_roi_feature(
                record,
                base_box_xyxy=candidate.box,
                pool_size=pool_size,
                feature_codec_mode=feature_codec_mode,
            )
            if roi_feature is None:
                continue
            reconstructed_features.append(roi_feature)
            roi_payload_bytes += int(nbytes)
            roi_source_packet_count += 1

        if roi_source_packet_count > packet_count_before:
            roi_request_count += 1

        mean_sim = _mean_pairwise_similarity(reconstructed_features)
        candidate_feature = _mean_feature(reconstructed_features)
        base_similarity = None
        if candidate_feature is not None and max_base_iou >= duplicate_overlap_iou:
            base_similarity, base_nbytes, base_packets = _mean_candidate_to_base_similarity(
                candidate_feature,
                candidate,
                base_candidates=base_candidates,
                identity_record=identity_record,
                pool_size=pool_size,
                feature_codec_mode=feature_codec_mode,
                overlap_iou_gate=duplicate_overlap_iou,
            )
            roi_payload_bytes += int(base_nbytes)
            roi_source_packet_count += int(base_packets)
        if mean_sim is None:
            if b3_keep:
                additions.append(candidate)
                kept_uncertain_count += 1
            continue

        feature_sims.append(mean_sim)
        if base_similarity is not None:
            base_sims.append(base_similarity)
        sim_01 = 0.5 * (mean_sim + 1.0)
        refined_score = geom_weight * float(candidate.score) + feature_weight * sim_01
        refined_score = _candidate_refined_score(
            candidate,
            mean_feature_similarity=mean_sim,
            base_similarity=base_similarity,
            image_width=image_width,
            image_height=image_height,
            min_support_sources=min_support_sources,
            geom_weight=geom_weight,
            feature_weight=feature_weight,
            feature_score_boost=feature_score_boost,
            support_score_boost_per_extra_source=support_score_boost_per_extra_source,
            small_box_score_boost=small_box_score_boost,
            duplicate_penalty=duplicate_score_penalty,
        )

        refined_candidate = ReviewedBox(
            box=candidate.box,
            score=refined_score,
            class_id=candidate.class_id,
            support_count=candidate.support_count,
            source_ids=candidate.source_ids,
            member_count=candidate.member_count,
        )
        duplicate_suspect = (
            base_similarity is not None
            and max_base_iou >= duplicate_overlap_iou
            and base_similarity >= duplicate_base_similarity_thres
            and float(candidate.score) <= duplicate_max_candidate_score
        )

        if b3_keep:
            keep_existing = refined_score >= accept_score_thres or sim_01 >= rescue_min_feature_similarity
            if duplicate_suspect:
                keep_existing = False
            if keep_existing:
                additions.append(refined_candidate)
                kept_uncertain_count += 1
            else:
                dropped_uncertain_count += 1
                if duplicate_suspect:
                    suppressed_duplicate_count += 1
            continue

        if duplicate_suspect:
            dropped_uncertain_count += 1
            suppressed_duplicate_count += 1
            continue

        rescue_ok = sim_01 >= rescue_min_feature_similarity and refined_score >= rescue_accept_score_thres
        if rescue_ok:
            additions.append(refined_candidate)
            kept_uncertain_count += 1
            rescued_candidate_count += 1
        else:
            dropped_uncertain_count += 1

    merged = list(base_candidates) + additions
    merged.sort(key=lambda item: float(item.score), reverse=True)
    mean_feature_similarity = None if not feature_sims else float(sum(feature_sims) / len(feature_sims))
    mean_base_similarity = None if not base_sims else float(sum(base_sims) / len(base_sims))
    return RoiFallbackResult(
        merged_candidates=tuple(merged),
        roi_payload_bytes=roi_payload_bytes,
        roi_request_count=roi_request_count,
        roi_source_packet_count=roi_source_packet_count,
        reviewed_uncertain_count=reviewed_uncertain_count,
        kept_uncertain_count=kept_uncertain_count,
        dropped_uncertain_count=dropped_uncertain_count,
        rescued_candidate_count=rescued_candidate_count,
        suppressed_duplicate_count=suppressed_duplicate_count,
        mean_feature_similarity=mean_feature_similarity,
        mean_base_similarity=mean_base_similarity,
    )
