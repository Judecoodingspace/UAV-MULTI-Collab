#!/usr/bin/env python3
"""Run a true-source M3OT smoke using two synchronized RGB streams.

This script is intentionally narrow. It keeps the existing B2/B3 backend
fusion logic unchanged, but replaces virtual crop sources with two real M3OT
RGB sources aligned by frame filename.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import run_backend_review_experiment as backend_exp  # noqa: E402
from detection.backend_review import CandidateBox, CropTransform, candidates_to_json, parse_detection_json  # noqa: E402
from detection.box_mapping import PointMapping, load_point_mapping  # noqa: E402

try:
    from jetson_split_executor import YoloSplitExecutorJetson as YoloSplitExecutor
except ImportError:
    from jetson_split_executor import YoloSplitExecutor


COMMON_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
WINNER_FIELDS = [
    "preference",
    "sender_device_id",
    "network_profile",
    "resolution",
    "degradation_scenario",
    "action_id",
    "action_name",
    "strategy_id",
    "split",
    "codec",
    "backend_review_enabled",
    "quality_overall_f1",
    "quality_small_recall",
    "mean_latency_ms",
    "mean_payload_bytes",
    "score",
]


def _parse_source_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected SOURCE_ID=IMAGE_DIR, got {spec!r}")
    source_id, path = spec.split("=", 1)
    source_id = source_id.strip()
    if not source_id:
        raise ValueError(f"Empty source_id in {spec!r}")
    return source_id, Path(path).expanduser()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M3OT true-source B2/B3 smoke.")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="SOURCE_ID=IMAGE_DIR",
        help="Repeatable real source stream, e.g. m3ot_1_rgb=data/M3OT/1/rgb/val/1-08/img1.",
    )
    parser.add_argument("--base-source-id", type=str, default="", help="Source used for B0/B1 and GT frame names.")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "best.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--frame-start", type=int, default=0, help="Optional 1-based numeric frame-name lower bound.")
    parser.add_argument("--frame-end", type=int, default=0, help="Optional 1-based numeric frame-name upper bound.")
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--cluster-iou-thres", type=float, default=0.30)
    parser.add_argument("--center-dist-diag-factor", type=float, default=0.30)
    parser.add_argument("--review-final-score-thres", type=float, default=0.25)
    parser.add_argument("--review-multi-source-score-thres", type=float, default=0.80)
    parser.add_argument("--review-min-support-sources", type=int, default=2)
    parser.add_argument("--support-bonus-per-extra-source", type=float, default=0.05)
    parser.add_argument("--augment-conflict-iou-thres", type=float, default=0.40)
    parser.add_argument("--gt-coco", type=Path, required=True)
    parser.add_argument("--gt-category-id", type=int, default=1)
    parser.add_argument("--pred-class-id", type=int, default=3)
    parser.add_argument("--target-class-ids", type=int, nargs="+", default=[3, 4, 5, 8])
    parser.add_argument("--source-mapping-json", type=Path, default=None)
    parser.add_argument(
        "--map-non-base-to-base",
        action="store_true",
        help="Map non-base source proposals into the base source coordinate frame before backend review.",
    )
    parser.add_argument("--eval-score-thres", type=float, default=0.25)
    parser.add_argument("--eval-iou-thres", type=float, default=0.50)
    parser.add_argument("--sender-device-id", type=str, default="m3ot_real_sources")
    parser.add_argument("--receiver-device-id", type=str, default="backend_uav")
    parser.add_argument("--network-profile", type=str, default="none")
    parser.add_argument("--ext", nargs="*", default=list(COMMON_IMAGE_EXTS))
    return parser.parse_args()


def _list_images(image_dir: Path, exts: Sequence[str]) -> Dict[str, Path]:
    cleaned = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in exts}
    if not image_dir.is_dir():
        raise FileNotFoundError(f"source image dir not found: {image_dir}")
    return {
        child.name: child
        for child in sorted(image_dir.iterdir())
        if child.is_file() and child.suffix.lower() in cleaned
    }


def _frame_number(name: str) -> int | None:
    stem = Path(name).stem
    try:
        return int(stem)
    except ValueError:
        return None


def _aligned_frames(
    sources: Sequence[tuple[str, Path]],
    exts: Sequence[str],
    max_images: int,
    *,
    frame_start: int = 0,
    frame_end: int = 0,
) -> List[tuple[str, Dict[str, Path]]]:
    by_source = [(source_id, _list_images(path, exts)) for source_id, path in sources]
    common = set(by_source[0][1])
    for _, images in by_source[1:]:
        common &= set(images)
    names = sorted(common)
    if frame_start > 0 or frame_end > 0:
        filtered = []
        for name in names:
            frame_no = _frame_number(name)
            if frame_no is None:
                continue
            if frame_start > 0 and frame_no < frame_start:
                continue
            if frame_end > 0 and frame_no > frame_end:
                continue
            filtered.append(name)
        names = filtered
    if max_images > 0:
        names = names[:max_images]
    if not names:
        raise RuntimeError("No aligned frame names found across sources.")
    return [(name, {source_id: images[name] for source_id, images in by_source}) for name in names]


def _preprocess_image(image_path: Path, *, device: torch.device, img_w: int, img_h: int) -> tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    view = cv2.resize(bgr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
    tensor = tensor.unsqueeze(0).to(device, non_blocking=True)
    backend_exp._ensure_cuda_sync(device)
    t1 = time.perf_counter()
    return tensor, (t1 - t0) * 1000.0


def _candidate_row(
    *,
    args: argparse.Namespace,
    source_id: str,
    image_name: str,
    image_path: Path,
    run_idx: int,
    strategy_id: str,
    strategy_name: str,
    action_id: str,
    action_name: str,
    conf_thres: float,
    max_det: int,
    preprocess_ms: float,
    infer_ms: float,
    post_ms: float,
    candidates_json: str,
    num_det: int,
) -> Dict[str, Any]:
    payload_bytes = len(candidates_json.encode("utf-8"))
    return {
        "sender_device_id": args.sender_device_id,
        "receiver_device_id": args.receiver_device_id,
        "network_profile": args.network_profile,
        "image_name": image_name,
        "image_path": str(image_path),
        "run_idx": run_idx,
        "virtual_uav_id": source_id,
        "view_kind": source_id,
        "view_crop_xyxy": "0,0,1,1",
        "degradation_scenario": "m3ot_real_source_clean",
        "view_degradation": "clean",
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "action_id": action_id,
        "action_name": action_name,
        "representation_id": "real_source_metadata",
        "representation_name": "real_source_detection_metadata",
        "split": "",
        "codec": "",
        "device": str(args.device),
        "img_h": args.img_h,
        "img_w": args.img_w,
        "conf_thres": conf_thres,
        "nms_iou_thres": args.nms_iou_thres,
        "max_det": max_det,
        "preprocess_ms_sender": preprocess_ms,
        "prefix_ms_sender": infer_ms,
        "compress_ms_sender": 0.0,
        "decompress_ms_receiver": 0.0,
        "infer_ms_receiver": 0.0,
        "post_ms_receiver": post_ms,
        "e2e_total_ms": preprocess_ms + infer_ms + post_ms,
        "payload_json_bytes": payload_bytes,
        "payload_feature_raw_bytes": 0,
        "payload_feature_compressed_bytes": 0,
        "transmission_payload_bytes": payload_bytes,
        "payload_layers": "",
        "candidate_num_det": num_det,
        "candidate_detections_json": candidates_json,
    }


def _run_candidates(args: argparse.Namespace, sources: Sequence[tuple[str, Path]]) -> List[Dict[str, Any]]:
    frames = _aligned_frames(
        sources,
        args.ext,
        args.max_images,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
    )
    device = torch.device(args.device)
    executor = YoloSplitExecutor(model_path=args.weights.expanduser().resolve(), device=device)
    num_classes = len(executor.wrapper.model.names)
    transform = CropTransform(
        view_id="real_source_identity",
        crop_xyxy=(0.0, 0.0, float(args.img_w), float(args.img_h)),
        view_width=args.img_w,
        view_height=args.img_h,
        base_width=args.img_w,
        base_height=args.img_h,
    )
    target_class_ids = {int(value) for value in args.target_class_ids} if args.target_class_ids else {args.pred_class_id}

    for _, source_paths in frames[: max(1, min(len(frames), args.warmup))]:
        for image_path in source_paths.values():
            for _ in range(args.warmup):
                tensor, _ = _preprocess_image(image_path, device=executor.device, img_w=args.img_w, img_h=args.img_h)
                raw_output = executor.forward_end_to_end_raw(tensor)
                backend_exp._postprocess_candidates(
                    raw_output,
                    source_id="warmup",
                    transform=transform,
                    conf_thres=args.bbox_conf_thres,
                    nms_iou_thres=args.nms_iou_thres,
                    max_det=args.max_det,
                    num_classes=num_classes,
                    target_class_ids=target_class_ids,
                )

    rows: List[Dict[str, Any]] = []
    for image_name, source_paths in frames:
        for run_idx in range(args.runs):
            for source_id, image_path in source_paths.items():
                tensor, preprocess_ms = _preprocess_image(
                    image_path,
                    device=executor.device,
                    img_w=args.img_w,
                    img_h=args.img_h,
                )
                backend_exp._ensure_cuda_sync(executor.device)
                t0 = time.perf_counter()
                raw_output = executor.forward_end_to_end_raw(tensor)
                backend_exp._ensure_cuda_sync(executor.device)
                t1 = time.perf_counter()
                infer_ms = (t1 - t0) * 1000.0

                bbox_candidates, bbox_post_ms = backend_exp._postprocess_candidates(
                    raw_output,
                    source_id=source_id,
                    transform=transform,
                    conf_thres=args.bbox_conf_thres,
                    nms_iou_thres=args.nms_iou_thres,
                    max_det=args.max_det,
                    num_classes=num_classes,
                    target_class_ids=target_class_ids,
                )
                bbox_json = candidates_to_json(bbox_candidates)
                rows.append(
                    _candidate_row(
                        args=args,
                        source_id=source_id,
                        image_name=image_name,
                        image_path=image_path,
                        run_idx=run_idx,
                        strategy_id="B0",
                        strategy_name="bbox_only_post_nms",
                        action_id="B0",
                        action_name="bbox_only_post_nms",
                        conf_thres=args.bbox_conf_thres,
                        max_det=args.max_det,
                        preprocess_ms=preprocess_ms,
                        infer_ms=infer_ms,
                        post_ms=bbox_post_ms,
                        candidates_json=bbox_json,
                        num_det=len(bbox_candidates),
                    )
                )

                proposal_candidates, proposal_post_ms = backend_exp._postprocess_candidates(
                    raw_output,
                    source_id=source_id,
                    transform=transform,
                    conf_thres=args.proposal_conf_thres,
                    nms_iou_thres=args.nms_iou_thres,
                    max_det=args.proposal_max_det,
                    num_classes=num_classes,
                    target_class_ids=target_class_ids,
                )
                proposal_json = candidates_to_json(proposal_candidates)
                rows.append(
                    _candidate_row(
                        args=args,
                        source_id=source_id,
                        image_name=image_name,
                        image_path=image_path,
                        run_idx=run_idx,
                        strategy_id="B1",
                        strategy_name="proposal_rich_low_conf",
                        action_id="B1",
                        action_name="proposal_rich_low_conf",
                        conf_thres=args.proposal_conf_thres,
                        max_det=args.proposal_max_det,
                        preprocess_ms=preprocess_ms,
                        infer_ms=infer_ms,
                        post_ms=proposal_post_ms,
                        candidates_json=proposal_json,
                        num_det=len(proposal_candidates),
                    )
                )
    return rows


def _map_row_candidates(
    row: Dict[str, Any],
    *,
    base_source_id: str,
    mapping: PointMapping,
) -> Dict[str, Any]:
    source_id = str(row["virtual_uav_id"])
    if source_id == base_source_id:
        return dict(row)
    mapped_candidates = []
    for candidate in parse_detection_json(row.get("candidate_detections_json", ""), source_id=source_id):
        mapped = mapping.map_box(candidate.box)
        if mapped is None:
            continue
        mapped_candidates.append(
            CandidateBox(
                box=mapped,
                score=candidate.score,
                class_id=candidate.class_id,
                source_id=candidate.source_id,
            )
        )
    mapped_row = dict(row)
    mapped_json = candidates_to_json(mapped_candidates)
    mapped_row["candidate_detections_json"] = mapped_json
    mapped_row["candidate_num_det"] = len(mapped_candidates)
    mapped_row["payload_json_bytes"] = len(mapped_json.encode("utf-8"))
    mapped_row["transmission_payload_bytes"] = mapped_row["payload_json_bytes"]
    return mapped_row


def _mapped_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    base_source_id: str,
    mapping: PointMapping,
) -> List[Dict[str, Any]]:
    return [_map_row_candidates(row, base_source_id=base_source_id, mapping=mapping) for row in rows]


def _run_review(args: argparse.Namespace, candidate_rows: Sequence[Dict[str, Any]], base_source_id: str) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, int], List[Dict[str, Any]]] = {}
    for row in candidate_rows:
        key = (str(row["image_name"]), str(row["strategy_id"]), int(row["run_idx"]))
        grouped.setdefault(key, []).append(row)

    review_args = SimpleNamespace(
        cluster_iou_thres=args.cluster_iou_thres,
        center_dist_diag_factor=args.center_dist_diag_factor,
        review_final_score_thres=args.review_final_score_thres,
        review_multi_source_score_thres=args.review_multi_source_score_thres,
        review_min_support_sources=args.review_min_support_sources,
        support_bonus_per_extra_source=args.support_bonus_per_extra_source,
        augment_conflict_iou_thres=args.augment_conflict_iou_thres,
    )
    mapping = load_point_mapping(args.source_mapping_json) if args.source_mapping_json and args.map_non_base_to_base else None

    out: List[Dict[str, Any]] = []
    image_runs = sorted({(str(row["image_name"]), int(row["run_idx"])) for row in candidate_rows})
    for image_name, run_idx in image_runs:
        b0_rows = grouped.get((image_name, "B0", run_idx), [])
        b1_rows = grouped.get((image_name, "B1", run_idx), [])
        base_b0 = next((row for row in b0_rows if row["virtual_uav_id"] == base_source_id), None)
        base_b1 = next((row for row in b1_rows if row["virtual_uav_id"] == base_source_id), None)
        if base_b0 is not None:
            out.append(backend_exp._make_raw_review_row(base_b0, action_id="B0", action_name="bbox_only_post_nms"))
        if base_b1 is not None:
            out.append(backend_exp._make_raw_review_row(base_b1, action_id="B1", action_name="proposal_rich_low_conf"))
        if b1_rows and mapping is None:
            out.append(
                backend_exp._make_reviewed_row(
                    b1_rows,
                    action_id="B2_RECALL",
                    action_name="proposal_rich_backend_review_recall_first",
                    args=review_args,
                )
            )
        if base_b0 is not None and b1_rows and mapping is None:
            out.append(
                backend_exp._make_augmented_row(
                    base_b0,
                    b1_rows,
                    action_id="B3_TUNED",
                    action_name="proposal_rich_backend_augment_tuned",
                    args=review_args,
                )
            )
        if b1_rows and mapping is not None:
            out.append(
                backend_exp._make_reviewed_row(
                    b1_rows,
                    action_id="B2_RECALL_IMAGE",
                    action_name="proposal_rich_backend_review_image_space",
                    args=review_args,
                )
            )
            mapped_b1_rows = _mapped_rows(b1_rows, base_source_id=base_source_id, mapping=mapping)
            out.append(
                backend_exp._make_reviewed_row(
                    mapped_b1_rows,
                    action_id="B2_RECALL_MAPPED",
                    action_name="proposal_rich_backend_review_mapped",
                    args=review_args,
                )
            )
        if base_b0 is not None and b1_rows and mapping is not None:
            out.append(
                backend_exp._make_augmented_row(
                    base_b0,
                    b1_rows,
                    action_id="B3_TUNED_IMAGE",
                    action_name="proposal_rich_backend_augment_image_space",
                    args=review_args,
                )
            )
            mapped_b1_rows = _mapped_rows(b1_rows, base_source_id=base_source_id, mapping=mapping)
            out.append(
                backend_exp._make_augmented_row(
                    base_b0,
                    mapped_b1_rows,
                    action_id="B3_TUNED_MAPPED",
                    action_name="proposal_rich_backend_augment_mapped",
                    args=review_args,
                )
            )
    return out


def _run_scale_eval(args: argparse.Namespace, review_csv: Path, scale_csv: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_phase2_scale_aware_gt.py"),
        "--detail-csv",
        str(review_csv),
        "--candidate-json-column",
        "candidate_detections_json",
        "--pred-class-id",
        str(args.pred_class_id),
        "--pred-class-ids",
        *[str(int(value)) for value in args.target_class_ids],
        "--gt-category-id",
        str(args.gt_category_id),
        "--score-thres",
        str(args.eval_score_thres),
        "--iou-thres",
        str(args.eval_iou_thres),
        "--gt-coco",
        str(args.gt_coco),
        "--output-csv",
        str(scale_csv),
    ]
    subprocess.run(cmd, check=True)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    sources = [_parse_source_spec(spec) for spec in args.source]
    if len(sources) < 2:
        raise ValueError("At least two --source entries are required for real-source fusion.")
    source_ids = [source_id for source_id, _ in sources]
    base_source_id = args.base_source_id or source_ids[0]
    if base_source_id not in source_ids:
        raise ValueError(f"--base-source-id {base_source_id!r} is not one of {source_ids!r}")

    out_dir = args.output_dir.expanduser().resolve()
    candidate_csv = out_dir / "candidate_detail.csv"
    review_csv = out_dir / "backend_review_detail.csv"
    scale_csv = out_dir / "scale_aware_gt.csv"
    summary_csv = out_dir / "cost_quality_summary.csv"
    winner_csv = out_dir / "task_winner_map.csv"

    candidate_rows = _run_candidates(args, sources)
    review_rows = _run_review(args, candidate_rows, base_source_id=base_source_id)
    _write_csv(candidate_csv, candidate_rows, backend_exp.CANDIDATE_FIELDS)
    _write_csv(review_csv, review_rows, backend_exp.REVIEW_FIELDS)
    _run_scale_eval(args, review_csv, scale_csv)
    summary_rows = backend_exp._build_summary(review_rows, scale_csv)
    winner_rows = backend_exp._build_winner_map(summary_rows)
    _write_csv(summary_csv, summary_rows, backend_exp.SUMMARY_FIELDS)
    _write_csv(winner_csv, winner_rows, WINNER_FIELDS)

    print("=" * 96)
    print(f"sources={','.join(source_ids)} | base_source_id={base_source_id}")
    print(f"candidate_rows={len(candidate_rows)} | backend_review_rows={len(review_rows)}")
    print(f"saved: {candidate_csv}")
    print(f"saved: {review_csv}")
    print(f"saved: {scale_csv}")
    print(f"saved: {summary_csv}")
    print(f"saved: {winner_csv}")
    print("=" * 96)


if __name__ == "__main__":
    main()
