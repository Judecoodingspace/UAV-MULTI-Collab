from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple


BoxXYXY = Tuple[float, float, float, float]


@dataclass(frozen=True)
class CropTransform:
    """Map detections from a virtual UAV crop view back to the base image."""

    view_id: str
    crop_xyxy: BoxXYXY
    view_width: int
    view_height: int
    base_width: int
    base_height: int


@dataclass(frozen=True)
class CandidateBox:
    box: BoxXYXY
    score: float
    class_id: int
    source_id: str = ""


@dataclass(frozen=True)
class ReviewedBox:
    box: BoxXYXY
    score: float
    class_id: int
    support_count: int
    source_ids: Tuple[str, ...]
    member_count: int


def clamp_box(box: Sequence[float], *, width: int, height: int) -> BoxXYXY | None:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _box_center(box: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _box_diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1))


def transform_box_to_base(box: Sequence[float], transform: CropTransform) -> BoxXYXY | None:
    x1, y1, x2, y2 = [float(v) for v in box]
    cx1, cy1, cx2, cy2 = transform.crop_xyxy
    crop_w = max(float(cx2) - float(cx1), 1.0)
    crop_h = max(float(cy2) - float(cy1), 1.0)
    sx = crop_w / max(float(transform.view_width), 1.0)
    sy = crop_h / max(float(transform.view_height), 1.0)
    mapped = (
        float(cx1) + x1 * sx,
        float(cy1) + y1 * sy,
        float(cx1) + x2 * sx,
        float(cy1) + y2 * sy,
    )
    return clamp_box(mapped, width=transform.base_width, height=transform.base_height)


def parse_detection_json(text: str, *, source_id: str = "") -> Tuple[CandidateBox, ...]:
    if not text:
        return ()
    payload = json.loads(text)
    boxes = payload.get("boxes_xyxy", [])
    scores = payload.get("scores", [])
    classes = payload.get("classes", [])
    out: List[CandidateBox] = []
    for idx, box in enumerate(boxes):
        score = float(scores[idx]) if idx < len(scores) else 1.0
        class_id = int(classes[idx]) if idx < len(classes) else 0
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(CandidateBox(box=(x1, y1, x2, y2), score=score, class_id=class_id, source_id=source_id))
    return tuple(out)


def candidates_to_json(candidates: Sequence[CandidateBox | ReviewedBox]) -> str:
    return json.dumps(
        {
            "boxes_xyxy": [list(item.box) for item in candidates],
            "scores": [float(item.score) for item in candidates],
            "classes": [int(item.class_id) for item in candidates],
            "support_counts": [int(getattr(item, "support_count", 1)) for item in candidates],
            "source_ids": [list(getattr(item, "source_ids", (getattr(item, "source_id", ""),))) for item in candidates],
            "num_det": len(candidates),
        },
        ensure_ascii=False,
    )


def transform_candidates_to_base(
    candidates: Iterable[CandidateBox],
    transform: CropTransform,
) -> Tuple[CandidateBox, ...]:
    out: List[CandidateBox] = []
    for item in candidates:
        mapped = transform_box_to_base(item.box, transform)
        if mapped is None:
            continue
        out.append(CandidateBox(box=mapped, score=item.score, class_id=item.class_id, source_id=item.source_id))
    return tuple(out)


def _cluster_matches(
    candidate: CandidateBox,
    cluster: Sequence[CandidateBox],
    *,
    iou_thres: float,
    center_dist_diag_factor: float,
) -> bool:
    if not cluster:
        return False
    if int(candidate.class_id) != int(cluster[0].class_id):
        return False
    c_x, c_y = _box_center(candidate.box)
    cand_diag = _box_diag(candidate.box)
    for member in cluster:
        if iou_xyxy(candidate.box, member.box) >= iou_thres:
            return True
        m_x, m_y = _box_center(member.box)
        mean_diag = (cand_diag + _box_diag(member.box)) / 2.0
        if math.hypot(c_x - m_x, c_y - m_y) <= center_dist_diag_factor * mean_diag:
            return True
    return False


def cluster_candidates(
    candidates: Sequence[CandidateBox],
    *,
    iou_thres: float = 0.3,
    center_dist_diag_factor: float = 0.5,
) -> Tuple[Tuple[CandidateBox, ...], ...]:
    clusters: List[List[CandidateBox]] = []
    for candidate in sorted(candidates, key=lambda item: float(item.score), reverse=True):
        matched_idx = -1
        for idx, cluster in enumerate(clusters):
            if _cluster_matches(
                candidate,
                cluster,
                iou_thres=iou_thres,
                center_dist_diag_factor=center_dist_diag_factor,
            ):
                matched_idx = idx
                break
        if matched_idx >= 0:
            clusters[matched_idx].append(candidate)
        else:
            clusters.append([candidate])
    return tuple(tuple(cluster) for cluster in clusters)


def _source_key(item: CandidateBox, fallback_idx: int) -> str:
    return item.source_id or f"source_{fallback_idx}"


def fuse_cluster(
    cluster: Sequence[CandidateBox],
    *,
    support_bonus_per_extra_source: float = 0.05,
) -> ReviewedBox:
    if not cluster:
        raise ValueError("cluster must not be empty")

    source_best_score: Dict[str, float] = {}
    source_ids: List[str] = []
    for idx, item in enumerate(cluster):
        source = _source_key(item, idx)
        source_best_score[source] = max(source_best_score.get(source, 0.0), min(max(float(item.score), 0.0), 1.0))
        if source not in source_ids:
            source_ids.append(source)

    miss_prob = 1.0
    for score in source_best_score.values():
        miss_prob *= 1.0 - score
    support_count = len(source_best_score)
    fused_score = 1.0 - miss_prob + support_bonus_per_extra_source * max(0, support_count - 1)
    fused_score = min(max(fused_score, 0.0), 1.0)

    weight_sum = sum(max(float(item.score), 1e-6) for item in cluster)
    coords = []
    for coord_idx in range(4):
        coords.append(sum(float(item.box[coord_idx]) * max(float(item.score), 1e-6) for item in cluster) / weight_sum)

    class_scores: Dict[int, float] = {}
    for item in cluster:
        class_scores[int(item.class_id)] = class_scores.get(int(item.class_id), 0.0) + max(float(item.score), 0.0)
    class_id = max(class_scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    return ReviewedBox(
        box=(coords[0], coords[1], coords[2], coords[3]),
        score=fused_score,
        class_id=class_id,
        support_count=support_count,
        source_ids=tuple(sorted(source_ids)),
        member_count=len(cluster),
    )


def review_candidates(
    candidates: Sequence[CandidateBox],
    *,
    cluster_iou_thres: float = 0.3,
    center_dist_diag_factor: float = 0.5,
    final_score_thres: float = 0.25,
    multi_source_score_thres: float = 0.15,
    min_support_sources: int = 2,
    support_bonus_per_extra_source: float = 0.05,
) -> Tuple[ReviewedBox, ...]:
    reviewed: List[ReviewedBox] = []
    for cluster in cluster_candidates(
        candidates,
        iou_thres=cluster_iou_thres,
        center_dist_diag_factor=center_dist_diag_factor,
    ):
        fused = fuse_cluster(cluster, support_bonus_per_extra_source=support_bonus_per_extra_source)
        keep = fused.score >= final_score_thres or (
            fused.support_count >= min_support_sources and fused.score >= multi_source_score_thres
        )
        if keep:
            reviewed.append(fused)
    reviewed.sort(key=lambda item: float(item.score), reverse=True)
    return tuple(reviewed)


def _overlaps_any_base(
    candidate: ReviewedBox,
    base_candidates: Sequence[CandidateBox],
    *,
    conflict_iou_thres: float,
) -> bool:
    for base in base_candidates:
        if int(candidate.class_id) != int(base.class_id):
            continue
        if iou_xyxy(candidate.box, base.box) >= conflict_iou_thres:
            return True
    return False


def augment_candidates(
    base_candidates: Sequence[CandidateBox],
    proposal_candidates: Sequence[CandidateBox],
    *,
    cluster_iou_thres: float = 0.3,
    center_dist_diag_factor: float = 0.5,
    multi_source_score_thres: float = 0.15,
    min_support_sources: int = 2,
    support_bonus_per_extra_source: float = 0.05,
    conflict_iou_thres: float = 0.5,
) -> Tuple[CandidateBox | ReviewedBox, ...]:
    """Keep base detections and append only multi-source, non-overlapping new targets."""

    reviewed = review_candidates(
        proposal_candidates,
        cluster_iou_thres=cluster_iou_thres,
        center_dist_diag_factor=center_dist_diag_factor,
        final_score_thres=1.01,
        multi_source_score_thres=multi_source_score_thres,
        min_support_sources=min_support_sources,
        support_bonus_per_extra_source=support_bonus_per_extra_source,
    )

    additions: List[ReviewedBox] = []
    for candidate in reviewed:
        if candidate.support_count < min_support_sources:
            continue
        if candidate.score < multi_source_score_thres:
            continue
        if _overlaps_any_base(candidate, base_candidates, conflict_iou_thres=conflict_iou_thres):
            continue
        additions.append(candidate)

    merged: List[CandidateBox | ReviewedBox] = list(base_candidates) + additions
    merged.sort(key=lambda item: float(item.score), reverse=True)
    return tuple(merged)
