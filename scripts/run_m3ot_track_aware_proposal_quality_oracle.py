#!/usr/bin/env python3
"""Label M3OT detector proposals with GT-track-confirmed oracle quality."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_backend_review_experiment as backend_exp  # noqa: E402
from detection.backend_review import CandidateBox, CropTransform, iou_xyxy  # noqa: E402
from detection.yolo_reid import FrozenYoloLayerExtractor, list_images, load_mot_gt, scale_xyxy, write_csv, xywh_to_xyxy  # noqa: E402


@dataclass(frozen=True)
class FrameBlock:
    name: str
    start: int
    end: int


@dataclass(frozen=True)
class TrackMatch:
    track_id: int
    iou: float
    visible_count: int
    required_count: int
    persistent: bool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a track-aware proposal-quality oracle for M3OT source1 proposals.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--train-frames", type=int, nargs=2, default=[1, 200])
    parser.add_argument("--sensitivity-blocks", type=int, nargs="+", default=[201, 250, 251, 300])
    parser.add_argument("--validation-block", type=int, nargs=2, default=[301, 400])
    parser.add_argument("--test-blocks", type=int, nargs="+", default=[401, 500, 501, 600])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--target-class-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--high-conf-thres", type=float, default=0.25)
    parser.add_argument("--base-overlap-iou", type=float, default=0.50)
    parser.add_argument("--match-ious", type=float, nargs="+", default=[0.30, 0.50])
    parser.add_argument("--neg-iou", type=float, default=0.10)
    parser.add_argument("--persistence-windows", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--retention-guard", type=float, default=0.85)
    parser.add_argument("--rejectable-guard", type=float, default=0.30)
    parser.add_argument("--ambiguous-guard", type=float, default=0.30)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _parse_blocks(values: Sequence[int], *, prefix: str) -> List[FrameBlock]:
    if len(values) % 2 != 0:
        raise ValueError(f"{prefix} blocks must contain START END pairs")
    out: List[FrameBlock] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        out.append(FrameBlock(name=f"{prefix}_{start}_{end}", start=start, end=end))
    return out


def _frame_mask(rows: Sequence[Mapping[str, object]], block: FrameBlock) -> np.ndarray:
    return np.asarray([block.start <= int(row["frame_id"]) <= block.end for row in rows], dtype=bool)


def _auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if int(y) in (0, 1)]
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _transform(args: argparse.Namespace) -> CropTransform:
    return CropTransform(
        view_id="source1_identity",
        crop_xyxy=(0.0, 0.0, float(args.img_w), float(args.img_h)),
        view_width=int(args.img_w),
        view_height=int(args.img_h),
        base_width=int(args.img_w),
        base_height=int(args.img_h),
    )


def _postprocess(raw_output: Any, *, source_id: str, conf_thres: float, max_det: int, args: argparse.Namespace) -> tuple[CandidateBox, ...]:
    candidates, _ = backend_exp._postprocess_candidates(
        raw_output,
        source_id=source_id,
        transform=_transform(args),
        conf_thres=float(conf_thres),
        nms_iou_thres=float(args.nms_iou_thres),
        max_det=int(max_det),
        num_classes=len(args.model_names),
        target_class_ids={int(value) for value in args.target_class_ids},
    )
    return candidates


def _scaled_gt_for_frame(gt_by_track: Mapping[int, Any], *, orig_w: int, orig_h: int, args: argparse.Namespace) -> Dict[int, tuple[float, float, float, float]]:
    out: Dict[int, tuple[float, float, float, float]] = {}
    for track_id, mot_box in gt_by_track.items():
        out[int(track_id)] = scale_xyxy(
            xywh_to_xyxy(mot_box.box_xywh),
            orig_w=int(orig_w),
            orig_h=int(orig_h),
            img_w=int(args.img_w),
            img_h=int(args.img_h),
        )
    return out


def best_gt_match(
    proposal_box: Sequence[float],
    gt_boxes: Mapping[int, Sequence[float]],
) -> tuple[int, float]:
    best_track_id = -1
    best_iou = 0.0
    for track_id, gt_box in gt_boxes.items():
        value = iou_xyxy(proposal_box, gt_box)
        if value > best_iou:
            best_iou = float(value)
            best_track_id = int(track_id)
    return best_track_id, best_iou


def track_visible_count(
    track_frames: Mapping[int, set[int]],
    *,
    track_id: int,
    frame_id: int,
    window: int,
    frame_start: int,
    frame_end: int,
) -> tuple[int, int]:
    half = int(window) // 2
    start = max(int(frame_start), int(frame_id) - half)
    end = min(int(frame_end), int(frame_id) + half)
    required = max(1, end - start + 1)
    count = sum(1 for fid in range(start, end + 1) if int(track_id) in track_frames.get(fid, set()))
    return int(count), int(required)


def assign_track_label(
    *,
    best_track_id: int,
    best_iou: float,
    track_frames: Mapping[int, set[int]],
    frame_id: int,
    match_iou: float,
    neg_iou: float,
    persistence_window: int,
    frame_start: int,
    frame_end: int,
) -> tuple[str, TrackMatch]:
    if float(best_iou) < float(neg_iou):
        return "negative", TrackMatch(-1, float(best_iou), 0, 0, False)
    if best_track_id < 0 or float(best_iou) < float(match_iou):
        return "ambiguous", TrackMatch(int(best_track_id), float(best_iou), 0, 0, False)
    visible, required = track_visible_count(
        track_frames,
        track_id=int(best_track_id),
        frame_id=int(frame_id),
        window=int(persistence_window),
        frame_start=int(frame_start),
        frame_end=int(frame_end),
    )
    persistent = int(visible) >= int(required)
    if persistent:
        return "positive", TrackMatch(int(best_track_id), float(best_iou), int(visible), int(required), True)
    return "ambiguous", TrackMatch(int(best_track_id), float(best_iou), int(visible), int(required), False)


def _overlaps_any(candidate: CandidateBox, bases: Sequence[CandidateBox], *, iou_thres: float) -> bool:
    return any(iou_xyxy(candidate.box, base.box) >= float(iou_thres) for base in bases)


def build_proposal_base_rows(
    *,
    extractor: FrozenYoloLayerExtractor,
    images: Mapping[int, Path],
    gt_by_frame: Mapping[int, Mapping[int, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    selected_frames = [fid for fid in sorted(images) if int(args.frame_start) <= fid <= int(args.frame_end)]
    for frame_id in selected_frames:
        _layer_output, raw_output, orig_w, orig_h = extractor.layer_and_raw_output(
            images[frame_id],
            img_w=int(args.img_w),
            img_h=int(args.img_h),
        )
        b0 = _postprocess(
            raw_output,
            source_id="source1",
            conf_thres=float(args.bbox_conf_thres),
            max_det=int(args.max_det),
            args=args,
        )
        proposals = _postprocess(
            raw_output,
            source_id="source1",
            conf_thres=float(args.proposal_conf_thres),
            max_det=int(args.proposal_max_det),
            args=args,
        )
        gt_boxes = _scaled_gt_for_frame(
            gt_by_frame.get(frame_id, {}),
            orig_w=int(orig_w),
            orig_h=int(orig_h),
            args=args,
        )
        for proposal_index, candidate in enumerate(proposals):
            best_track_id, best_iou = best_gt_match(candidate.box, gt_boxes)
            is_high = float(candidate.score) >= float(args.high_conf_thres)
            overlaps_b0 = _overlaps_any(candidate, b0, iou_thres=float(args.base_overlap_iou))
            if is_high:
                subset = "high_conf"
            elif not overlaps_b0:
                subset = "low_conf_promotion_like"
            else:
                subset = "low_conf_overlaps_b0"
            rows.append(
                {
                    "frame_id": int(frame_id),
                    "proposal_index": int(proposal_index),
                    "score": float(candidate.score),
                    "class_id": int(candidate.class_id),
                    "box_xyxy": ",".join(_fmt(float(value)) for value in candidate.box),
                    "is_high_conf": int(is_high),
                    "is_low_conf_promotion_like": int(subset == "low_conf_promotion_like"),
                    "overlaps_b0": int(overlaps_b0),
                    "subset": subset,
                    "best_gt_track_id": int(best_track_id),
                    "best_gt_iou": float(best_iou),
                    "gt_count_frame": int(len(gt_boxes)),
                    "b0_count_frame": int(len(b0)),
                    "proposal_count_frame": int(len(proposals)),
                }
            )
    return rows


def _track_frames_from_gt(gt_by_frame: Mapping[int, Mapping[int, Any]]) -> Dict[int, set[int]]:
    out: Dict[int, set[int]] = {}
    for frame_id, by_track in gt_by_frame.items():
        out[int(frame_id)] = {int(track_id) for track_id in by_track}
    return out


def expand_label_rows(
    base_rows: Sequence[Mapping[str, object]],
    *,
    track_frames: Mapping[int, set[int]],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for base in base_rows:
        for match_iou in args.match_ious:
            for window in args.persistence_windows:
                label, match = assign_track_label(
                    best_track_id=int(base["best_gt_track_id"]),
                    best_iou=float(base["best_gt_iou"]),
                    track_frames=track_frames,
                    frame_id=int(base["frame_id"]),
                    match_iou=float(match_iou),
                    neg_iou=float(args.neg_iou),
                    persistence_window=int(window),
                    frame_start=int(args.frame_start),
                    frame_end=int(args.frame_end),
                )
                rows.append(
                    {
                        **base,
                        "match_iou": _fmt(float(match_iou)),
                        "neg_iou": _fmt(float(args.neg_iou)),
                        "persistence_window": int(window),
                        "oracle_label": label,
                        "oracle_positive": int(label == "positive"),
                        "oracle_negative": int(label == "negative"),
                        "oracle_ambiguous": int(label == "ambiguous"),
                        "confirmed_track_id": int(match.track_id),
                        "confirmed_track_iou": _fmt(float(match.iou)),
                        "track_visible_count": int(match.visible_count),
                        "track_required_count": int(match.required_count),
                        "track_persistent": int(match.persistent),
                    }
                )
    return rows


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if int(den) > 0 else float("nan")


def summarize_filter_by_block(
    rows: Sequence[Mapping[str, object]],
    blocks: Sequence[FrameBlock],
    *,
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    combos = sorted({(str(r["match_iou"]), int(r["persistence_window"])) for r in rows})
    for match_iou, window in combos:
        config_rows = [r for r in rows if str(r["match_iou"]) == match_iou and int(r["persistence_window"]) == window]
        for block in blocks:
            mask = _frame_mask(config_rows, block)
            block_rows = [r for r, keep in zip(config_rows, mask) if keep]
            total = len(block_rows)
            positives = sum(int(r["oracle_positive"]) for r in block_rows)
            negatives = sum(int(r["oracle_negative"]) for r in block_rows)
            ambiguous = sum(int(r["oracle_ambiguous"]) for r in block_rows)
            gt_valid = [r for r in block_rows if float(r["best_gt_iou"]) >= float(match_iou)]
            invalid_low = [
                r
                for r in block_rows
                if int(r["is_low_conf_promotion_like"]) == 1 and float(r["best_gt_iou"]) < float(args.neg_iou)
            ]
            high_conf = [r for r in block_rows if int(r["is_high_conf"]) == 1]
            valid_retention = _rate(sum(int(r["oracle_positive"]) for r in gt_valid), len(gt_valid))
            low_rejectable = _rate(sum(int(r["oracle_negative"]) for r in invalid_low), len(invalid_low))
            ambiguous_rate = _rate(ambiguous, total)
            high_unconfirmed_fp = _rate(sum(1 for r in high_conf if int(r["oracle_positive"]) == 0), len(high_conf))
            passed = int(
                math.isfinite(valid_retention)
                and math.isfinite(low_rejectable)
                and math.isfinite(ambiguous_rate)
                and valid_retention >= float(args.retention_guard)
                and low_rejectable >= float(args.rejectable_guard)
                and ambiguous_rate <= float(args.ambiguous_guard)
            )
            out.append(
                {
                    "match_iou": match_iou,
                    "persistence_window": int(window),
                    "block": block.name,
                    "frame_start": block.start,
                    "frame_end": block.end,
                    "n": total,
                    "positive": positives,
                    "negative": negatives,
                    "ambiguous": ambiguous,
                    "positive_rate": _fmt(_rate(positives, total)),
                    "negative_rate": _fmt(_rate(negatives, total)),
                    "ambiguous_rate": _fmt(ambiguous_rate),
                    "gt_valid_count": len(gt_valid),
                    "valid_proposal_retention": _fmt(valid_retention),
                    "invalid_low_conf_count": len(invalid_low),
                    "invalid_low_conf_rejectable_rate": _fmt(low_rejectable),
                    "high_conf_count": len(high_conf),
                    "high_conf_unconfirmed_fp_rate": _fmt(high_unconfirmed_fp),
                    "passes_guard": passed,
                }
            )
    return out


def summarize_overall(block_rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    configs = sorted({(str(r["match_iou"]), int(r["persistence_window"])) for r in block_rows})
    required = {"validation_301_400", "test_401_500"}
    out: List[Dict[str, object]] = []
    for match_iou, window in configs:
        selected = [r for r in block_rows if str(r["match_iou"]) == match_iou and int(r["persistence_window"]) == window]
        pass_blocks = {str(r["block"]) for r in selected if int(r["passes_guard"]) == 1}
        out.append(
            {
                "match_iou": match_iou,
                "persistence_window": int(window),
                "passes_validation_301_400": int("validation_301_400" in pass_blocks),
                "passes_test_401_500": int("test_401_500" in pass_blocks),
                "passes_acceptance": int(required.issubset(pass_blocks)),
            }
        )
    return out


def summarize_track_persistence(
    gt_by_frame: Mapping[int, Mapping[int, Any]],
    *,
    frame_start: int,
    frame_end: int,
    windows: Sequence[int],
) -> List[Dict[str, object]]:
    track_frames: Dict[int, List[int]] = {}
    for frame_id, by_track in gt_by_frame.items():
        if int(frame_start) <= int(frame_id) <= int(frame_end):
            for track_id in by_track:
                track_frames.setdefault(int(track_id), []).append(int(frame_id))
    rows: List[Dict[str, object]] = []
    for track_id, frames in sorted(track_frames.items()):
        frame_set = set(frames)
        row: Dict[str, object] = {
            "track_id": int(track_id),
            "visible_frames": len(frames),
            "first_frame": min(frames),
            "last_frame": max(frames),
            "span_frames": max(frames) - min(frames) + 1,
        }
        for window in windows:
            confirmed = 0
            for frame_id in frames:
                count, required = track_visible_count(
                    {fid: {track_id} for fid in frame_set},
                    track_id=track_id,
                    frame_id=frame_id,
                    window=int(window),
                    frame_start=int(frame_start),
                    frame_end=int(frame_end),
                )
                confirmed += int(count >= required)
            row[f"confirmed_frames_w{int(window)}"] = confirmed
            row[f"confirmed_rate_w{int(window)}"] = _fmt(_rate(confirmed, len(frames)))
        rows.append(row)
    return rows


def summarize_score_separability(rows: Sequence[Mapping[str, object]], blocks: Sequence[FrameBlock]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    combos = sorted({(str(r["match_iou"]), int(r["persistence_window"])) for r in rows})
    subsets = ["all", "high_conf", "low_conf_promotion_like"]
    for match_iou, window in combos:
        config_rows = [r for r in rows if str(r["match_iou"]) == match_iou and int(r["persistence_window"]) == window]
        for block in blocks:
            block_rows = [r for r in config_rows if block.start <= int(r["frame_id"]) <= block.end]
            for subset in subsets:
                if subset == "all":
                    selected = block_rows
                else:
                    selected = [r for r in block_rows if str(r["subset"]) == subset]
                binary = [r for r in selected if int(r["oracle_ambiguous"]) == 0]
                scores = [float(r["score"]) for r in binary]
                labels = [int(r["oracle_positive"]) for r in binary]
                pos_scores = [float(r["score"]) for r in selected if int(r["oracle_positive"]) == 1]
                neg_scores = [float(r["score"]) for r in selected if int(r["oracle_negative"]) == 1]
                out.append(
                    {
                        "match_iou": match_iou,
                        "persistence_window": int(window),
                        "block": block.name,
                        "subset": subset,
                        "n": len(selected),
                        "binary_n": len(binary),
                        "positive": sum(labels),
                        "negative": len(labels) - sum(labels),
                        "score_auc_pos_vs_neg": _fmt(_auc(scores, labels)),
                        "score_mean_positive": _fmt(float(np.mean(pos_scores)) if pos_scores else float("nan")),
                        "score_mean_negative": _fmt(float(np.mean(neg_scores)) if neg_scores else float("nan")),
                    }
                )
    return out


def main() -> None:
    args = _parse_args()
    t0 = time.perf_counter()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(args.image_dir)
    gt_by_frame = load_mot_gt(args.gt)
    selected_images = {fid: path for fid, path in images.items() if int(args.frame_start) <= fid <= int(args.frame_end)}
    if not selected_images:
        raise RuntimeError("No images selected")

    extractor = FrozenYoloLayerExtractor(weights=args.weights, device=args.device, layer=int(args.layer))
    args.model_names = tuple(extractor.executor.wrapper.model.names)
    base_rows = build_proposal_base_rows(extractor=extractor, images=selected_images, gt_by_frame=gt_by_frame, args=args)
    track_frames = _track_frames_from_gt(gt_by_frame)
    label_rows = expand_label_rows(base_rows, track_frames=track_frames, args=args)

    train_block = FrameBlock(f"train_{args.train_frames[0]}_{args.train_frames[1]}", int(args.train_frames[0]), int(args.train_frames[1]))
    sensitivity_blocks = _parse_blocks(args.sensitivity_blocks, prefix="sensitivity")
    validation_block = FrameBlock(f"validation_{args.validation_block[0]}_{args.validation_block[1]}", int(args.validation_block[0]), int(args.validation_block[1]))
    test_blocks = _parse_blocks(args.test_blocks, prefix="test")
    all_block = FrameBlock("overall", int(args.frame_start), int(args.frame_end))
    blocks = [all_block, train_block, *sensitivity_blocks, validation_block, *test_blocks]

    by_block = summarize_filter_by_block(label_rows, blocks, args=args)
    summary = summarize_overall(by_block)
    persistence = summarize_track_persistence(
        gt_by_frame,
        frame_start=int(args.frame_start),
        frame_end=int(args.frame_end),
        windows=[int(value) for value in args.persistence_windows],
    )
    separability = summarize_score_separability(label_rows, blocks)

    label_fields = [
        "frame_id",
        "proposal_index",
        "score",
        "class_id",
        "box_xyxy",
        "subset",
        "is_high_conf",
        "is_low_conf_promotion_like",
        "overlaps_b0",
        "best_gt_track_id",
        "best_gt_iou",
        "match_iou",
        "neg_iou",
        "persistence_window",
        "oracle_label",
        "oracle_positive",
        "oracle_negative",
        "oracle_ambiguous",
        "confirmed_track_id",
        "confirmed_track_iou",
        "track_visible_count",
        "track_required_count",
        "track_persistent",
        "gt_count_frame",
        "b0_count_frame",
        "proposal_count_frame",
    ]
    write_csv(output_dir / "proposal_track_labels.csv", label_rows, label_fields)
    write_csv(output_dir / "track_persistence_summary.csv", persistence, list(persistence[0].keys()) if persistence else ["track_id"])
    write_csv(output_dir / "oracle_filter_summary.csv", summary, list(summary[0].keys()) if summary else ["match_iou"])
    write_csv(output_dir / "oracle_filter_by_block.csv", by_block, list(by_block[0].keys()) if by_block else ["match_iou"])
    write_csv(output_dir / "score_separability_summary.csv", separability, list(separability[0].keys()) if separability else ["match_iou"])

    metadata = {
        "experiment_id": "exp_20260524_003_track_aware_proposal_quality_oracle",
        "image_dir": str(args.image_dir),
        "gt": str(args.gt),
        "weights": str(args.weights),
        "output_dir": str(output_dir),
        "device": args.device,
        "frames": [int(args.frame_start), int(args.frame_end)],
        "proposal_conf_thres": float(args.proposal_conf_thres),
        "bbox_conf_thres": float(args.bbox_conf_thres),
        "high_conf_thres": float(args.high_conf_thres),
        "match_ious": [float(value) for value in args.match_ious],
        "neg_iou": float(args.neg_iou),
        "persistence_windows": [int(value) for value in args.persistence_windows],
        "model_names": list(args.model_names),
        "n_frames": len(selected_images),
        "n_base_proposals": len(base_rows),
        "n_label_rows": len(label_rows),
        "elapsed_sec": time.perf_counter() - t0,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
