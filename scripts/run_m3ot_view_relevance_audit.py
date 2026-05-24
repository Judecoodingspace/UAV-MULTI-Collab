#!/usr/bin/env python3
"""Audit whether synchronized M3OT support views are relevant to target views."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from scripts.run_m3ot_gt_track_state_probe import (
    FrameRange,
    MatchedTrack,
    MotBox,
    build_track_ages,
    iou_xyxy,
    load_mot_boxes,
    match_track,
    parse_box,
)


@dataclass(frozen=True)
class BlockSummary:
    name: str
    frame_start: int
    frame_end: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit M3OT source-view relevance before cross-UAV promotion/fusion experiments."
    )
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--target-gt", type=Path, required=True, help="T-UAV/source1 MOT gt.txt")
    parser.add_argument("--support-gt", type=Path, required=True, help="S-UAV/source2 MOT gt.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=600)
    parser.add_argument("--gt-match-iou", type=float, default=0.50)
    parser.add_argument("--support-high-conf", type=float, default=0.50)
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 200, 201, 250, 251, 300, 301, 400, 401, 500, 501, 600])
    return parser.parse_args()


def _fmt(value: float) -> str:
    if not math.isfinite(float(value)):
        return ""
    return f"{float(value):.6f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _read_candidate_rows(path: Path, *, frame_start: int, frame_end: int) -> List[Dict[str, str]]:
    required = {
        "frame_id",
        "mode",
        "label",
        "local_index",
        "support_index",
        "local_score",
        "support_score",
        "reid_similarity",
        "local_box",
        "support_box",
    }
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows:
        missing = sorted(required - set(rows[0]))
        if missing:
            raise RuntimeError(f"{path} missing required columns: {missing}")
    selected = [
        row
        for row in rows
        if int(float(row["frame_id"])) >= int(frame_start) and int(float(row["frame_id"])) <= int(frame_end)
    ]
    selected.sort(
        key=lambda row: (
            int(float(row["frame_id"])),
            row.get("mode", ""),
            int(float(row.get("local_index", 0))),
            int(float(row.get("support_index", 0))),
        )
    )
    return selected


def _parse_blocks(values: Sequence[int]) -> List[BlockSummary]:
    if len(values) % 2 != 0:
        raise ValueError("--blocks must contain START END pairs")
    blocks: List[BlockSummary] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        blocks.append(BlockSummary(name=f"{start}_{end}", frame_start=start, frame_end=end))
    return blocks


def _track_ids(gt_by_frame: Mapping[int, Sequence[MotBox]], frame_id: int) -> set[int]:
    return {int(box.track_id) for box in gt_by_frame.get(int(frame_id), ())}


def _frame_rows(
    *,
    target_gt: Mapping[int, Sequence[MotBox]],
    support_gt: Mapping[int, Sequence[MotBox]],
    frame_start: int,
    frame_end: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for frame_id in range(int(frame_start), int(frame_end) + 1):
        target_tracks = _track_ids(target_gt, frame_id)
        support_tracks = _track_ids(support_gt, frame_id)
        shared_tracks = target_tracks & support_tracks
        rows.append(
            {
                "frame_id": frame_id,
                "target_track_count": len(target_tracks),
                "support_track_count": len(support_tracks),
                "shared_track_count": len(shared_tracks),
                "shared_track_ratio_target": _fmt(len(shared_tracks) / len(target_tracks)) if target_tracks else "",
                "shared_track_ratio_support": _fmt(len(shared_tracks) / len(support_tracks)) if support_tracks else "",
                "has_shared_track": int(bool(shared_tracks)),
            }
        )
    return rows


def _target_rows(
    *,
    target_gt: Mapping[int, Sequence[MotBox]],
    support_gt: Mapping[int, Sequence[MotBox]],
    frame_start: int,
    frame_end: int,
) -> List[Dict[str, object]]:
    by_track: Dict[int, Dict[str, object]] = {}
    for frame_id in range(int(frame_start), int(frame_end) + 1):
        target_tracks = _track_ids(target_gt, frame_id)
        support_tracks = _track_ids(support_gt, frame_id)
        for track_id in target_tracks:
            item = by_track.setdefault(
                int(track_id),
                {
                    "track_id": int(track_id),
                    "target_visible_frames": 0,
                    "support_visible_frames": 0,
                    "first_frame": frame_id,
                    "last_frame": frame_id,
                },
            )
            item["target_visible_frames"] = int(item["target_visible_frames"]) + 1
            item["support_visible_frames"] = int(item["support_visible_frames"]) + int(track_id in support_tracks)
            item["first_frame"] = min(int(item["first_frame"]), frame_id)
            item["last_frame"] = max(int(item["last_frame"]), frame_id)
    rows = []
    for item in sorted(by_track.values(), key=lambda row: int(row["track_id"])):
        target_visible = int(item["target_visible_frames"])
        support_visible = int(item["support_visible_frames"])
        rows.append(
            {
                **item,
                "target_visible_in_support_rate": _fmt(support_visible / target_visible) if target_visible else "",
                "support_never_visible": int(support_visible == 0),
                "support_always_visible": int(target_visible > 0 and support_visible == target_visible),
            }
        )
    return rows


def _enrich_candidate_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    target_gt: Mapping[int, Sequence[MotBox]],
    support_gt: Mapping[int, Sequence[MotBox]],
    gt_match_iou: float,
    support_high_conf: float,
) -> List[Dict[str, object]]:
    target_ages = build_track_ages(target_gt)
    support_ages = build_track_ages(support_gt)
    enriched: List[Dict[str, object]] = []
    for row in rows:
        frame_id = int(float(row["frame_id"]))
        local_match = match_track(parse_box(row["local_box"]), frame_id, target_gt, target_ages, iou_thres=gt_match_iou)
        support_match = match_track(parse_box(row["support_box"]), frame_id, support_gt, support_ages, iou_thres=gt_match_iou)

        target_tracks = _track_ids(target_gt, frame_id)
        support_tracks = _track_ids(support_gt, frame_id)
        local_valid = int(local_match.track_id >= 0)
        support_gt_matched = int(support_match.track_id >= 0)
        target_visible_in_support = int(local_valid and int(local_match.track_id) in support_tracks)
        support_detected_same_track = int(local_valid and support_gt_matched and int(local_match.track_id) == int(support_match.track_id))
        same_gt_track_id = support_detected_same_track

        support_score = float(row["support_score"])
        support_high_conf_flag = int(support_score >= float(support_high_conf))
        high_conf_support_noise = int(support_high_conf_flag and not support_detected_same_track)
        false_local_with_support_evidence = int((not local_valid) and support_gt_matched)

        # For the 2x2 diagnostic requested by the experiment, "support_relevant"
        # means "same-track support exists" for valid local proposals, and
        # "some high-confidence support evidence exists" for invalid local
        # proposals. The raw same-track and GT-matched fields are also emitted.
        support_relevant = int(support_detected_same_track if local_valid else (support_high_conf_flag and support_gt_matched))

        enriched.append(
            {
                **row,
                "frame_id": frame_id,
                "label": int(float(row["label"])),
                "local_score": _fmt(float(row["local_score"])),
                "support_score": _fmt(support_score),
                "reid_similarity": _fmt(float(row["reid_similarity"])),
                "local_gt_track_id": int(local_match.track_id),
                "support_gt_track_id": int(support_match.track_id),
                "local_gt_iou": _fmt(float(local_match.iou)),
                "support_gt_iou": _fmt(float(support_match.iou)),
                "local_valid": local_valid,
                "support_gt_matched": support_gt_matched,
                "target_visible_in_support": target_visible_in_support,
                "support_detected_same_track": support_detected_same_track,
                "same_gt_track_id": same_gt_track_id,
                "support_high_conf": support_high_conf_flag,
                "high_conf_support_noise": high_conf_support_noise,
                "false_local_with_support_evidence": false_local_with_support_evidence,
                "support_relevant": support_relevant,
                "frame_target_track_count": len(target_tracks),
                "frame_support_track_count": len(support_tracks),
                "frame_shared_track_count": len(target_tracks & support_tracks),
            }
        )
    return enriched


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def _aggregate_candidate_rows(rows: Sequence[Mapping[str, object]], *, name: str, frame_start: int, frame_end: int) -> Dict[str, object]:
    selected = [row for row in rows if int(row["frame_id"]) >= frame_start and int(row["frame_id"]) <= frame_end]
    n = len(selected)
    local_valid = sum(int(row["local_valid"]) for row in selected)
    support_relevant = sum(int(row["support_relevant"]) for row in selected)
    same_track = sum(int(row["support_detected_same_track"]) for row in selected)
    target_visible = sum(int(row["target_visible_in_support"]) for row in selected)
    high_conf = sum(int(row["support_high_conf"]) for row in selected)
    noise = sum(int(row["high_conf_support_noise"]) for row in selected)
    false_local_with_support = sum(int(row["false_local_with_support_evidence"]) for row in selected)
    valid_rows = [row for row in selected if int(row["local_valid"]) == 1]
    invalid_rows = [row for row in selected if int(row["local_valid"]) == 0]
    valid_without_support = sum(1 for row in valid_rows if int(row["support_detected_same_track"]) == 0)
    categories = {
        "local_valid1_support_relevant1": sum(1 for row in selected if int(row["local_valid"]) == 1 and int(row["support_relevant"]) == 1),
        "local_valid1_support_relevant0": sum(1 for row in selected if int(row["local_valid"]) == 1 and int(row["support_relevant"]) == 0),
        "local_valid0_support_relevant1": sum(1 for row in selected if int(row["local_valid"]) == 0 and int(row["support_relevant"]) == 1),
        "local_valid0_support_relevant0": sum(1 for row in selected if int(row["local_valid"]) == 0 and int(row["support_relevant"]) == 0),
    }
    return {
        "split": name,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "candidate_rows": n,
        "local_valid": local_valid,
        "support_relevant": support_relevant,
        "target_visible_in_support_rate": _fmt(_ratio(target_visible, local_valid)),
        "local_valid_but_no_support_rate": _fmt(_ratio(valid_without_support, local_valid)),
        "support_detected_same_track_rate": _fmt(_ratio(same_track, local_valid)),
        "support_noise_rate": _fmt(_ratio(noise, high_conf)),
        "false_local_with_support_evidence_rate": _fmt(_ratio(false_local_with_support, len(invalid_rows))),
        **categories,
    }


def _aggregate_frame_rows(rows: Sequence[Mapping[str, object]], *, name: str, frame_start: int, frame_end: int) -> Dict[str, object]:
    selected = [row for row in rows if int(row["frame_id"]) >= frame_start and int(row["frame_id"]) <= frame_end]
    ratios = [
        float(row["shared_track_ratio_target"])
        for row in selected
        if row.get("shared_track_ratio_target", "") != ""
    ]
    shared_counts = [int(row["shared_track_count"]) for row in selected]
    return {
        "split": name,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frames": len(selected),
        "frames_with_target_tracks": sum(1 for row in selected if int(row["target_track_count"]) > 0),
        "frames_with_shared_tracks": sum(1 for row in selected if int(row["shared_track_count"]) > 0),
        "frame_shared_track_ratio_mean": _fmt(float(np.mean(ratios)) if ratios else float("nan")),
        "frame_shared_track_ratio_p10": _fmt(float(np.percentile(ratios, 10)) if ratios else float("nan")),
        "frame_shared_track_ratio_p50": _fmt(float(np.percentile(ratios, 50)) if ratios else float("nan")),
        "frame_shared_track_ratio_p90": _fmt(float(np.percentile(ratios, 90)) if ratios else float("nan")),
        "shared_track_count_mean": _fmt(float(np.mean(shared_counts)) if shared_counts else float("nan")),
    }


def _support_noise_rows(rows: Sequence[Mapping[str, object]], blocks: Sequence[BlockSummary]) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for block in [BlockSummary("overall", min(int(row["frame_id"]) for row in rows), max(int(row["frame_id"]) for row in rows)), *blocks]:
        selected = [row for row in rows if int(row["frame_id"]) >= block.frame_start and int(row["frame_id"]) <= block.frame_end]
        high_conf_rows = [row for row in selected if int(row["support_high_conf"]) == 1]
        noise_rows = [row for row in high_conf_rows if int(row["high_conf_support_noise"]) == 1]
        valid_high_conf = [row for row in high_conf_rows if int(row["local_valid"]) == 1]
        invalid_high_conf = [row for row in high_conf_rows if int(row["local_valid"]) == 0]
        output.append(
            {
                "split": block.name,
                "frame_start": block.frame_start,
                "frame_end": block.frame_end,
                "candidate_rows": len(selected),
                "high_conf_support_rows": len(high_conf_rows),
                "high_conf_support_noise_rows": len(noise_rows),
                "support_noise_rate": _fmt(_ratio(len(noise_rows), len(high_conf_rows))),
                "valid_local_high_conf_support_rows": len(valid_high_conf),
                "valid_local_high_conf_wrong_support_rate": _fmt(
                    _ratio(sum(1 for row in valid_high_conf if int(row["support_detected_same_track"]) == 0), len(valid_high_conf))
                ),
                "invalid_local_high_conf_support_rows": len(invalid_high_conf),
                "invalid_local_high_conf_gt_matched_rate": _fmt(
                    _ratio(sum(1 for row in invalid_high_conf if int(row["support_gt_matched"]) == 1), len(invalid_high_conf))
                ),
            }
        )
    return output


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    target_gt = load_mot_boxes(args.target_gt)
    support_gt = load_mot_boxes(args.support_gt)
    candidate_rows = _read_candidate_rows(args.candidate_csv, frame_start=args.frame_start, frame_end=args.frame_end)
    blocks = _parse_blocks(args.blocks)

    frame_rows = _frame_rows(
        target_gt=target_gt,
        support_gt=support_gt,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
    )
    target_rows = _target_rows(
        target_gt=target_gt,
        support_gt=support_gt,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
    )
    proposal_rows = _enrich_candidate_rows(
        candidate_rows,
        target_gt=target_gt,
        support_gt=support_gt,
        gt_match_iou=float(args.gt_match_iou),
        support_high_conf=float(args.support_high_conf),
    )

    overall_block = BlockSummary("overall", int(args.frame_start), int(args.frame_end))
    block_rows = []
    for block in [overall_block, *blocks]:
        frame_part = _aggregate_frame_rows(frame_rows, name=block.name, frame_start=block.frame_start, frame_end=block.frame_end)
        candidate_part = _aggregate_candidate_rows(proposal_rows, name=block.name, frame_start=block.frame_start, frame_end=block.frame_end)
        block_rows.append({**frame_part, **candidate_part})

    support_noise = _support_noise_rows(proposal_rows, blocks)

    _write_csv(
        output_dir / "frame_relevance_summary.csv",
        frame_rows,
        [
            "frame_id",
            "target_track_count",
            "support_track_count",
            "shared_track_count",
            "shared_track_ratio_target",
            "shared_track_ratio_support",
            "has_shared_track",
        ],
    )
    _write_csv(
        output_dir / "target_relevance_summary.csv",
        target_rows,
        [
            "track_id",
            "target_visible_frames",
            "support_visible_frames",
            "target_visible_in_support_rate",
            "support_never_visible",
            "support_always_visible",
            "first_frame",
            "last_frame",
        ],
    )
    _write_csv(
        output_dir / "proposal_support_relevance.csv",
        proposal_rows,
        [
            "frame_id",
            "mode",
            "label",
            "local_index",
            "support_index",
            "local_score",
            "support_score",
            "reid_similarity",
            "local_gt_track_id",
            "support_gt_track_id",
            "local_gt_iou",
            "support_gt_iou",
            "local_valid",
            "support_gt_matched",
            "target_visible_in_support",
            "support_detected_same_track",
            "same_gt_track_id",
            "support_high_conf",
            "high_conf_support_noise",
            "false_local_with_support_evidence",
            "support_relevant",
            "frame_target_track_count",
            "frame_support_track_count",
            "frame_shared_track_count",
            "local_box",
            "support_box",
        ],
    )
    _write_csv(
        output_dir / "view_relevance_by_block.csv",
        block_rows,
        [
            "split",
            "frame_start",
            "frame_end",
            "frames",
            "frames_with_target_tracks",
            "frames_with_shared_tracks",
            "frame_shared_track_ratio_mean",
            "frame_shared_track_ratio_p10",
            "frame_shared_track_ratio_p50",
            "frame_shared_track_ratio_p90",
            "shared_track_count_mean",
            "candidate_rows",
            "local_valid",
            "support_relevant",
            "target_visible_in_support_rate",
            "local_valid_but_no_support_rate",
            "support_detected_same_track_rate",
            "support_noise_rate",
            "false_local_with_support_evidence_rate",
            "local_valid1_support_relevant1",
            "local_valid1_support_relevant0",
            "local_valid0_support_relevant1",
            "local_valid0_support_relevant0",
        ],
    )
    _write_csv(
        output_dir / "support_noise_summary.csv",
        support_noise,
        [
            "split",
            "frame_start",
            "frame_end",
            "candidate_rows",
            "high_conf_support_rows",
            "high_conf_support_noise_rows",
            "support_noise_rate",
            "valid_local_high_conf_support_rows",
            "valid_local_high_conf_wrong_support_rate",
            "invalid_local_high_conf_support_rows",
            "invalid_local_high_conf_gt_matched_rate",
        ],
    )

    summary = {
        "candidate_csv": str(args.candidate_csv),
        "target_gt": str(args.target_gt),
        "support_gt": str(args.support_gt),
        "frame_range": [int(args.frame_start), int(args.frame_end)],
        "gt_match_iou": float(args.gt_match_iou),
        "support_high_conf": float(args.support_high_conf),
        "overall": block_rows[0],
        "outputs": [
            "frame_relevance_summary.csv",
            "target_relevance_summary.csv",
            "proposal_support_relevance.csv",
            "view_relevance_by_block.csv",
            "support_noise_summary.csv",
        ],
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
