from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


BoxXYXY = Tuple[float, float, float, float]
BUCKETS = ("small", "medium", "large")
ALL_BUCKETS = ("overall",) + BUCKETS


@dataclass(frozen=True)
class LabeledBox:
    box: BoxXYXY
    class_id: int | None = None


@dataclass(frozen=True)
class ScoredBox:
    score: float
    box: BoxXYXY
    class_id: int | None = None


@dataclass(frozen=True)
class CountMetrics:
    n_gt: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap50: float


def safe_div(num: float, den: float) -> float:
    if den <= 0.0:
        return 0.0
    return num / den


def box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    union = box_area(a) + box_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def bucket_for_box(
    box: Sequence[float],
    *,
    image_width: int,
    image_height: int,
    small_area_ratio: float = 0.01,
    large_area_ratio: float = 0.05,
) -> str:
    image_area = max(float(image_width) * float(image_height), 1.0)
    ratio = box_area(box) / image_area
    if ratio < small_area_ratio:
        return "small"
    if ratio < large_area_ratio:
        return "medium"
    return "large"


def _class_matches(gt: LabeledBox, pred: ScoredBox, require_class_match: bool) -> bool:
    if not require_class_match:
        return True
    if gt.class_id is None or pred.class_id is None:
        return True
    return int(gt.class_id) == int(pred.class_id)


def _target_indices_for_bucket(
    gt_boxes: Sequence[LabeledBox],
    *,
    bucket: str | None,
    image_width: int,
    image_height: int,
    small_area_ratio: float,
    large_area_ratio: float,
) -> tuple[set[int], set[int]]:
    if bucket is None:
        return set(range(len(gt_boxes))), set()

    target: set[int] = set()
    ignored: set[int] = set()
    for idx, gt in enumerate(gt_boxes):
        gt_bucket = bucket_for_box(
            gt.box,
            image_width=image_width,
            image_height=image_height,
            small_area_ratio=small_area_ratio,
            large_area_ratio=large_area_ratio,
        )
        if gt_bucket == bucket:
            target.add(idx)
        else:
            ignored.add(idx)
    return target, ignored


def _greedy_counts_for_bucket(
    gt_boxes: Sequence[LabeledBox],
    pred_boxes: Sequence[ScoredBox],
    *,
    bucket: str | None,
    image_width: int,
    image_height: int,
    iou_thres: float,
    score_thres: float,
    small_area_ratio: float,
    large_area_ratio: float,
    require_class_match: bool,
) -> tuple[int, int, int, int]:
    target_indices, ignored_indices = _target_indices_for_bucket(
        gt_boxes,
        bucket=bucket,
        image_width=image_width,
        image_height=image_height,
        small_area_ratio=small_area_ratio,
        large_area_ratio=large_area_ratio,
    )
    preds = [pred for pred in pred_boxes if float(pred.score) >= score_thres]
    preds.sort(key=lambda item: float(item.score), reverse=True)

    matched: set[int] = set()
    tp = 0
    fp = 0
    for pred in preds:
        best_iou = 0.0
        best_idx = -1
        for idx in target_indices:
            if idx in matched:
                continue
            gt = gt_boxes[idx]
            if not _class_matches(gt, pred, require_class_match):
                continue
            cur_iou = iou_xyxy(pred.box, gt.box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thres:
            matched.add(best_idx)
            tp += 1
            continue

        ignored_match = False
        for idx in ignored_indices:
            gt = gt_boxes[idx]
            if not _class_matches(gt, pred, require_class_match):
                continue
            if iou_xyxy(pred.box, gt.box) >= iou_thres:
                ignored_match = True
                break
        if not ignored_match:
            fp += 1

    fn = len(target_indices) - tp
    return len(target_indices), tp, fp, fn


def _ap_for_bucket(
    gt_boxes: Sequence[LabeledBox],
    pred_boxes: Sequence[ScoredBox],
    *,
    bucket: str | None,
    image_width: int,
    image_height: int,
    iou_thres: float,
    small_area_ratio: float,
    large_area_ratio: float,
    require_class_match: bool,
) -> float:
    target_indices, ignored_indices = _target_indices_for_bucket(
        gt_boxes,
        bucket=bucket,
        image_width=image_width,
        image_height=image_height,
        small_area_ratio=small_area_ratio,
        large_area_ratio=large_area_ratio,
    )
    total_gt = len(target_indices)
    if total_gt == 0:
        return float("nan")

    preds = sorted(pred_boxes, key=lambda item: float(item.score), reverse=True)
    matched: set[int] = set()
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for pred in preds:
        best_iou = 0.0
        best_idx = -1
        for idx in target_indices:
            if idx in matched:
                continue
            gt = gt_boxes[idx]
            if not _class_matches(gt, pred, require_class_match):
                continue
            cur_iou = iou_xyxy(pred.box, gt.box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thres:
            matched.add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
            continue

        ignored_match = False
        for idx in ignored_indices:
            gt = gt_boxes[idx]
            if not _class_matches(gt, pred, require_class_match):
                continue
            if iou_xyxy(pred.box, gt.box) >= iou_thres:
                ignored_match = True
                break
        if ignored_match:
            continue
        tp_flags.append(0)
        fp_flags.append(1)

    if not tp_flags:
        return 0.0

    cum_tp: list[float] = []
    cum_fp: list[float] = []
    tp_total = 0
    fp_total = 0
    for tp, fp in zip(tp_flags, fp_flags):
        tp_total += tp
        fp_total += fp
        cum_tp.append(float(tp_total))
        cum_fp.append(float(fp_total))

    recalls = [value / float(total_gt) for value in cum_tp]
    precisions = [
        cum_tp[idx] / max(cum_tp[idx] + cum_fp[idx], 1e-12)
        for idx in range(len(cum_tp))
    ]

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    ap = 0.0
    for idx in range(1, len(mrec)):
        if mrec[idx] != mrec[idx - 1]:
            ap += (mrec[idx] - mrec[idx - 1]) * mpre[idx]
    return ap


def compute_count_metrics(
    gt_boxes: Sequence[LabeledBox],
    pred_boxes: Sequence[ScoredBox],
    *,
    image_width: int,
    image_height: int,
    iou_thres: float = 0.5,
    score_thres: float = 0.25,
    small_area_ratio: float = 0.01,
    large_area_ratio: float = 0.05,
    require_class_match: bool = True,
) -> Dict[str, CountMetrics]:
    out: Dict[str, CountMetrics] = {}
    for bucket_name in ALL_BUCKETS:
        bucket = None if bucket_name == "overall" else bucket_name
        n_gt, tp, fp, fn = _greedy_counts_for_bucket(
            gt_boxes,
            pred_boxes,
            bucket=bucket,
            image_width=image_width,
            image_height=image_height,
            iou_thres=iou_thres,
            score_thres=score_thres,
            small_area_ratio=small_area_ratio,
            large_area_ratio=large_area_ratio,
            require_class_match=require_class_match,
        )
        precision = safe_div(float(tp), float(tp + fp))
        recall = safe_div(float(tp), float(tp + fn))
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        ap50 = _ap_for_bucket(
            gt_boxes,
            pred_boxes,
            bucket=bucket,
            image_width=image_width,
            image_height=image_height,
            iou_thres=iou_thres,
            small_area_ratio=small_area_ratio,
            large_area_ratio=large_area_ratio,
            require_class_match=require_class_match,
        )
        out[bucket_name] = CountMetrics(
            n_gt=n_gt,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            ap50=ap50,
        )
    return out


def flatten_bucket_metrics(metrics: Dict[str, CountMetrics]) -> Dict[str, float | int]:
    out: Dict[str, float | int] = {}
    for bucket in ALL_BUCKETS:
        item = metrics[bucket]
        suffix = "" if bucket == "overall" else f"_{bucket}"
        out[f"n_gt{suffix}"] = item.n_gt
        out[f"tp{suffix}"] = item.tp
        out[f"fp{suffix}"] = item.fp
        out[f"fn{suffix}"] = item.fn
        out[f"precision{suffix}"] = item.precision
        out[f"recall{suffix}"] = item.recall
        out[f"f1{suffix}"] = item.f1
        out[f"ap50{suffix}"] = item.ap50
    return out


def finite_or_blank(value: float | int | str) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)
