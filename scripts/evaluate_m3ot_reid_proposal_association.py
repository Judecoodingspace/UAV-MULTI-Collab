#!/usr/bin/env python3
"""Evaluate M3OT cross-source ReID association on detector proposals."""

from __future__ import annotations

import argparse
import csv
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
from detection.backend_review import CandidateBox, CropTransform  # noqa: E402
from detection.yolo_reid import (  # noqa: E402
    FrozenYoloLayerExtractor,
    MeanMaxL2Head,
    auc_from_scores,
    average_precision,
    build_head_from_checkpoint,
    embed_tensor,
    feature_roi_xyxy,
    fmt_float,
    iou_xyxy,
    list_images,
    load_mot_gt,
    scale_xyxy,
    write_csv,
    xywh_to_xyxy,
)


@dataclass(frozen=True)
class ProposalSample:
    action_id: str
    source_id: str
    source_index: int
    frame_id: int
    proposal_index: int
    box_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    matched_track_id: int
    matched_iou: float
    roi: torch.Tensor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ReID association on M3OT detector proposals.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--variant", type=str, default="gem_proj")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=301)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--roi-size", type=int, default=8)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--min-roi-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--eval-action-ids", nargs="+", default=["B0", "B1"])
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--gt-match-iou-thres", type=float, default=0.50)
    parser.add_argument("--target-class-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--pair-score-sample-limit", type=int, default=5000)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _frame_id_from_path(path: Path) -> int:
    return int(path.stem)


def _aligned_frame_ids(images_a: Mapping[int, Path], images_b: Mapping[int, Path], *, start: int, end: int) -> List[int]:
    common = sorted(set(images_a) & set(images_b))
    return [frame_id for frame_id in common if int(start) <= frame_id <= int(end)]


def _scaled_gt_boxes(
    gt_by_track: Mapping[int, Any],
    *,
    orig_w: int,
    orig_h: int,
    img_w: int,
    img_h: int,
) -> Dict[int, tuple[float, float, float, float]]:
    out: Dict[int, tuple[float, float, float, float]] = {}
    for track_id, mot_box in gt_by_track.items():
        out[int(track_id)] = scale_xyxy(
            xywh_to_xyxy(mot_box.box_xywh),
            orig_w=orig_w,
            orig_h=orig_h,
            img_w=img_w,
            img_h=img_h,
        )
    return out


def _match_candidate_to_gt(
    candidate: CandidateBox,
    gt_boxes: Mapping[int, Sequence[float]],
    *,
    iou_thres: float,
) -> tuple[int, float]:
    best_track = -1
    best_iou = 0.0
    for track_id, gt_box in gt_boxes.items():
        value = iou_xyxy(candidate.box, gt_box)
        if value > best_iou:
            best_iou = value
            best_track = int(track_id)
    if best_iou < float(iou_thres):
        return -1, best_iou
    return best_track, best_iou


def _postprocess_actions(
    raw_output: Any,
    *,
    source_id: str,
    args: argparse.Namespace,
    num_classes: int,
) -> Dict[str, tuple[CandidateBox, ...]]:
    transform = CropTransform(
        view_id="real_source_identity",
        crop_xyxy=(0.0, 0.0, float(args.img_w), float(args.img_h)),
        view_width=int(args.img_w),
        view_height=int(args.img_h),
        base_width=int(args.img_w),
        base_height=int(args.img_h),
    )
    target_class_ids = {int(value) for value in args.target_class_ids}
    out: Dict[str, tuple[CandidateBox, ...]] = {}
    if "B0" in args.eval_action_ids:
        out["B0"], _ = backend_exp._postprocess_candidates(
            raw_output,
            source_id=source_id,
            transform=transform,
            conf_thres=float(args.bbox_conf_thres),
            nms_iou_thres=float(args.nms_iou_thres),
            max_det=int(args.max_det),
            num_classes=num_classes,
            target_class_ids=target_class_ids,
        )
    if "B1" in args.eval_action_ids:
        out["B1"], _ = backend_exp._postprocess_candidates(
            raw_output,
            source_id=source_id,
            transform=transform,
            conf_thres=float(args.proposal_conf_thres),
            nms_iou_thres=float(args.nms_iou_thres),
            max_det=int(args.proposal_max_det),
            num_classes=num_classes,
            target_class_ids=target_class_ids,
        )
    return out


def _extract_samples_for_source(
    *,
    extractor: FrozenYoloLayerExtractor,
    image_path: Path,
    source_id: str,
    source_index: int,
    gt_by_track: Mapping[int, Any],
    args: argparse.Namespace,
) -> tuple[List[ProposalSample], List[Dict[str, object]]]:
    frame_id = _frame_id_from_path(image_path)
    layer_output, raw_output, orig_w, orig_h = extractor.layer_and_raw_output(
        image_path,
        img_w=int(args.img_w),
        img_h=int(args.img_h),
    )
    candidates_by_action = _postprocess_actions(
        raw_output,
        source_id=source_id,
        args=args,
        num_classes=len(extractor.executor.wrapper.model.names),
    )
    gt_boxes = _scaled_gt_boxes(
        gt_by_track,
        orig_w=orig_w,
        orig_h=orig_h,
        img_w=int(args.img_w),
        img_h=int(args.img_h),
    )
    samples: List[ProposalSample] = []
    match_rows: List[Dict[str, object]] = []
    for action_id, candidates in candidates_by_action.items():
        for proposal_index, candidate in enumerate(candidates):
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
            matched_track_id, matched_iou = _match_candidate_to_gt(
                candidate,
                gt_boxes,
                iou_thres=float(args.gt_match_iou_thres),
            )
            samples.append(
                ProposalSample(
                    action_id=action_id,
                    source_id=source_id,
                    source_index=source_index,
                    frame_id=frame_id,
                    proposal_index=proposal_index,
                    box_xyxy=tuple(float(value) for value in candidate.box),
                    score=float(candidate.score),
                    class_id=int(candidate.class_id),
                    matched_track_id=matched_track_id,
                    matched_iou=float(matched_iou),
                    roi=roi,
                )
            )
            match_rows.append(
                {
                    "action_id": action_id,
                    "source_id": source_id,
                    "frame_id": frame_id,
                    "proposal_index": proposal_index,
                    "score": fmt_float(float(candidate.score)),
                    "class_id": int(candidate.class_id),
                    "matched_track_id": matched_track_id,
                    "matched_iou": fmt_float(float(matched_iou)),
                }
            )
    return samples, match_rows


def _sample_to_payload(sample: ProposalSample) -> Dict[str, object]:
    return {
        "action_id": sample.action_id,
        "source_id": sample.source_id,
        "source_index": sample.source_index,
        "frame_id": sample.frame_id,
        "proposal_index": sample.proposal_index,
        "box_xyxy": sample.box_xyxy,
        "score": sample.score,
        "class_id": sample.class_id,
        "matched_track_id": sample.matched_track_id,
        "matched_iou": sample.matched_iou,
        "roi": sample.roi,
    }


def _sample_from_payload(row: Mapping[str, object]) -> ProposalSample:
    return ProposalSample(
        action_id=str(row["action_id"]),
        source_id=str(row["source_id"]),
        source_index=int(row["source_index"]),
        frame_id=int(row["frame_id"]),
        proposal_index=int(row["proposal_index"]),
        box_xyxy=tuple(float(value) for value in row["box_xyxy"]),  # type: ignore[arg-type]
        score=float(row["score"]),
        class_id=int(row["class_id"]),
        matched_track_id=int(row["matched_track_id"]),
        matched_iou=float(row["matched_iou"]),
        roi=row["roi"],  # type: ignore[arg-type]
    )


def _build_or_load_samples(args: argparse.Namespace, cache_path: Path) -> tuple[List[ProposalSample], List[Dict[str, object]]]:
    if cache_path.is_file() and not args.refresh_cache:
        payload = torch.load(cache_path, map_location="cpu")
        samples = [_sample_from_payload(row) for row in payload["samples"]]
        return samples, list(payload.get("match_rows", []))

    images_a = list_images(args.source_a_image_dir)
    images_b = list_images(args.source_b_image_dir)
    gt_a = load_mot_gt(args.source_a_gt)
    gt_b = load_mot_gt(args.source_b_gt)
    frame_ids = _aligned_frame_ids(images_a, images_b, start=int(args.frame_start), end=int(args.frame_end))
    if not frame_ids:
        raise RuntimeError("No aligned frame ids found")

    extractor = FrozenYoloLayerExtractor(weights=args.weights, device=args.device, layer=int(args.layer))
    samples: List[ProposalSample] = []
    match_rows: List[Dict[str, object]] = []
    for frame_id in frame_ids:
        source_a_samples, source_a_matches = _extract_samples_for_source(
            extractor=extractor,
            image_path=images_a[frame_id],
            source_id=str(args.source_a_id),
            source_index=0,
            gt_by_track=gt_a.get(frame_id, {}),
            args=args,
        )
        source_b_samples, source_b_matches = _extract_samples_for_source(
            extractor=extractor,
            image_path=images_b[frame_id],
            source_id=str(args.source_b_id),
            source_index=1,
            gt_by_track=gt_b.get(frame_id, {}),
            args=args,
        )
        samples.extend(source_a_samples)
        samples.extend(source_b_samples)
        match_rows.extend(source_a_matches)
        match_rows.extend(source_b_matches)
        if frame_id % 50 == 0:
            print(f"processed_frame={frame_id}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "samples": [_sample_to_payload(sample) for sample in samples],
            "match_rows": match_rows,
        },
        cache_path,
    )
    return samples, match_rows


def _summarize_detection_matches(samples: Sequence[ProposalSample]) -> List[Dict[str, object]]:
    grouped: Dict[tuple[str, str], List[ProposalSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.action_id, sample.source_id)].append(sample)
    rows: List[Dict[str, object]] = []
    for (action_id, source_id), items in sorted(grouped.items()):
        matched = [item for item in items if item.matched_track_id >= 0]
        rows.append(
            {
                "action_id": action_id,
                "source_id": source_id,
                "n_proposals": len(items),
                "n_matched": len(matched),
                "match_rate": fmt_float(len(matched) / len(items) if items else float("nan")),
                "n_unique_tracks": len({item.matched_track_id for item in matched}),
                "mean_score": fmt_float(sum(item.score for item in items) / len(items) if items else float("nan")),
                "mean_matched_iou": fmt_float(
                    sum(item.matched_iou for item in matched) / len(matched) if matched else float("nan")
                ),
            }
        )
    return rows


def _evaluate_action_variant(
    *,
    action_id: str,
    variant: str,
    samples: Sequence[ProposalSample],
    embeddings: np.ndarray,
) -> tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    by_frame_source: Dict[tuple[int, int], List[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        if sample.action_id == action_id:
            by_frame_source[(sample.frame_id, sample.source_index)].append(idx)

    rank_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    candidate_counts: List[int] = []
    ap_values: List[float] = []
    reciprocal: List[float] = []
    top_hits = {1: 0, 3: 0, 5: 0}

    for (frame_id, source_index), anchor_indices in sorted(by_frame_source.items()):
        if source_index != 0:
            continue
        candidate_indices = by_frame_source.get((frame_id, 1), [])
        if len(candidate_indices) < 2:
            continue
        candidate_tracks = np.asarray([samples[idx].matched_track_id for idx in candidate_indices], dtype=np.int32)
        candidate_emb = embeddings[candidate_indices]
        for anchor_idx in anchor_indices:
            anchor = samples[anchor_idx]
            if anchor.matched_track_id < 0:
                continue
            is_positive = candidate_tracks == int(anchor.matched_track_id)
            if not bool(is_positive.any()):
                continue
            scores = candidate_emb @ embeddings[anchor_idx]
            order = np.argsort(-scores)
            sorted_positive = is_positive[order].astype(np.float32)
            positive_positions = np.flatnonzero(sorted_positive > 0)
            if positive_positions.size == 0:
                continue
            rank = int(positive_positions[0] + 1)
            ap = average_precision(sorted_positive)
            candidate_counts.append(int(len(candidate_indices)))
            ap_values.append(float(ap))
            reciprocal.append(1.0 / float(rank))
            for k in top_hits:
                if rank <= k:
                    top_hits[k] += 1
            positive_score = float(scores[order[positive_positions[0]]])
            rank_rows.append(
                {
                    "action_id": action_id,
                    "variant": variant,
                    "frame_id": frame_id,
                    "anchor_proposal_index": anchor.proposal_index,
                    "anchor_track_id": anchor.matched_track_id,
                    "positive_rank": rank,
                    "candidate_count": int(len(candidate_indices)),
                    "positive_score": fmt_float(positive_score),
                    "ap": fmt_float(ap),
                    "reciprocal_rank": fmt_float(1.0 / float(rank)),
                }
            )
            for candidate_idx, score, label in zip(candidate_indices, scores.tolist(), is_positive.tolist()):
                candidate = samples[candidate_idx]
                row = {
                    "action_id": action_id,
                    "variant": variant,
                    "frame_id": frame_id,
                    "anchor_proposal_index": anchor.proposal_index,
                    "anchor_track_id": anchor.matched_track_id,
                    "candidate_proposal_index": candidate.proposal_index,
                    "candidate_track_id": candidate.matched_track_id,
                    "label": int(bool(label)),
                    "score": fmt_float(float(score)),
                }
                pair_rows.append(row)
                if label:
                    pos_scores.append(float(score))
                else:
                    neg_scores.append(float(score))

    n_query = len(rank_rows)
    summary = {
        "action_id": action_id,
        "variant": variant,
        "n_query": n_query,
        "n_pair": len(pair_rows),
        "n_positive_pair": len(pos_scores),
        "n_negative_pair": len(neg_scores),
        "mean_candidate_count": fmt_float(float(np.mean(candidate_counts)) if candidate_counts else float("nan")),
        "auc": fmt_float(auc_from_scores(pos_scores, neg_scores)),
        "rank1": fmt_float(top_hits[1] / n_query if n_query else float("nan")),
        "rank3": fmt_float(top_hits[3] / n_query if n_query else float("nan")),
        "rank5": fmt_float(top_hits[5] / n_query if n_query else float("nan")),
        "mrr": fmt_float(float(np.mean(reciprocal)) if reciprocal else float("nan")),
        "map": fmt_float(float(np.mean(ap_values)) if ap_values else float("nan")),
    }
    return summary, rank_rows, pair_rows


def _evaluate(samples: Sequence[ProposalSample], args: argparse.Namespace) -> tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    if not samples:
        raise RuntimeError("No proposal samples available")
    rois = torch.stack([sample.roi for sample in samples], dim=0).contiguous()
    device = torch.device(args.device)
    models = {
        "meanmax_l2": MeanMaxL2Head(),
        str(args.variant): build_head_from_checkpoint(
            args.head_checkpoint,
            in_channels=int(rois.shape[1]),
            variant=str(args.variant),
            map_location="cpu",
        ),
    }
    embeddings_by_variant = {
        variant: embed_tensor(model, rois, device=device, batch_size=int(args.eval_batch_size))
        for variant, model in models.items()
    }
    summary_rows: List[Dict[str, object]] = []
    rank_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    for action_id in args.eval_action_ids:
        for variant, embeddings in embeddings_by_variant.items():
            summary, ranks, pairs = _evaluate_action_variant(
                action_id=str(action_id),
                variant=variant,
                samples=samples,
                embeddings=embeddings,
            )
            summary_rows.append(summary)
            rank_rows.extend(ranks)
            pair_rows.extend(pairs)
            print(
                f"{action_id}/{variant}: rank1={summary['rank1']} rank3={summary['rank3']} "
                f"rank5={summary['rank5']} map={summary['map']} auc={summary['auc']}"
            )
    return summary_rows, rank_rows, pair_rows


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / f"proposal_cache_l{args.layer}_r{args.roi_size}_{args.frame_start}_{args.frame_end}.pt"
    samples, match_rows = _build_or_load_samples(args, cache_path)
    detection_summary = _summarize_detection_matches(samples)
    summary_rows, rank_rows, pair_rows = _evaluate(samples, args)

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
        {"key": "gt_match_iou_thres", "value": float(args.gt_match_iou_thres)},
        {"key": "device", "value": str(args.device)},
    ]

    write_csv(output_dir / "run_metadata.csv", metadata_rows, ["key", "value"])
    write_csv(
        output_dir / "proposal_detection_match_summary.csv",
        detection_summary,
        [
            "action_id",
            "source_id",
            "n_proposals",
            "n_matched",
            "match_rate",
            "n_unique_tracks",
            "mean_score",
            "mean_matched_iou",
        ],
    )
    write_csv(
        output_dir / "proposal_match_detail.csv",
        match_rows,
        ["action_id", "source_id", "frame_id", "proposal_index", "score", "class_id", "matched_track_id", "matched_iou"],
    )
    write_csv(
        output_dir / "proposal_reid_summary.csv",
        summary_rows,
        [
            "action_id",
            "variant",
            "n_query",
            "n_pair",
            "n_positive_pair",
            "n_negative_pair",
            "mean_candidate_count",
            "auc",
            "rank1",
            "rank3",
            "rank5",
            "mrr",
            "map",
        ],
    )
    write_csv(
        output_dir / "proposal_reid_rank_detail.csv",
        rank_rows,
        [
            "action_id",
            "variant",
            "frame_id",
            "anchor_proposal_index",
            "anchor_track_id",
            "positive_rank",
            "candidate_count",
            "positive_score",
            "ap",
            "reciprocal_rank",
        ],
    )
    pair_fields = [
        "action_id",
        "variant",
        "frame_id",
        "anchor_proposal_index",
        "anchor_track_id",
        "candidate_proposal_index",
        "candidate_track_id",
        "label",
        "score",
    ]
    write_csv(output_dir / "proposal_reid_pair_scores_sample.csv", pair_rows[: int(args.pair_score_sample_limit)], pair_fields)
    write_csv(output_dir / "proposal_reid_pair_scores.csv", pair_rows, pair_fields)

    print("=" * 96)
    print(f"saved: {output_dir / 'proposal_reid_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
