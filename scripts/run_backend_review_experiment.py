#!/usr/bin/env python3
"""
Run the first-stage backend review experiment.

Compared strategies:
  B0: bbox-only, identity UAV view, normal confidence threshold.
  B1: proposal-rich, identity UAV view, low confidence threshold.
  B2: proposal-rich from pseudo multi-UAV views + metadata backend review.
  S0: split feature, identity UAV view, original YOLO head.
  S1: split feature from pseudo multi-UAV views + metadata backend fusion.

The pseudo multi-UAV views are deterministic crops of the same resized frame.
This is not a substitute for real synchronized multi-UAV data; it is a fast
way to test whether proposal-rich metadata fusion is already a strong baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from compression.split_payload_codec_v1 import SplitPayloadCodecV1  # noqa: E402
from detection.backend_review import (  # noqa: E402
    CandidateBox,
    CropTransform,
    augment_candidates,
    candidates_to_json,
    parse_detection_json,
    review_candidates,
    transform_candidates_to_base,
)
from detection.degradation import (  # noqa: E402
    SUPPORTED_DEGRADATION_SCENARIOS,
    apply_degradation,
    is_supported_degradation_scenario,
    scenario_for_view,
)
from detection.postprocess_v1 import DetectionSet, postprocess_raw_output  # noqa: E402
from detection.roi_feature_fallback import (  # noqa: E402
    RoiSourceFeatureRecord,
    roi_feature_fallback_candidates,
)

try:
    from jetson_split_executor import YoloSplitExecutorJetson as YoloSplitExecutor
except ImportError:
    from jetson_split_executor import YoloSplitExecutor


COMMON_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


CANDIDATE_FIELDS = [
    "sender_device_id",
    "receiver_device_id",
    "network_profile",
    "image_name",
    "image_path",
    "run_idx",
    "virtual_uav_id",
    "view_kind",
    "view_crop_xyxy",
    "degradation_scenario",
    "view_degradation",
    "strategy_id",
    "strategy_name",
    "action_id",
    "action_name",
    "representation_id",
    "representation_name",
    "split",
    "codec",
    "device",
    "img_h",
    "img_w",
    "conf_thres",
    "nms_iou_thres",
    "max_det",
    "preprocess_ms_sender",
    "prefix_ms_sender",
    "compress_ms_sender",
    "decompress_ms_receiver",
    "infer_ms_receiver",
    "post_ms_receiver",
    "e2e_total_ms",
    "payload_json_bytes",
    "payload_feature_raw_bytes",
    "payload_feature_compressed_bytes",
    "transmission_payload_bytes",
    "payload_layers",
    "candidate_num_det",
    "candidate_detections_json",
]


REVIEW_FIELDS = [
    "sender_device_id",
    "receiver_device_id",
    "network_profile",
    "action_id",
    "action_name",
    "reference_action_id",
    "image_name",
    "run_idx",
    "strategy_id",
    "strategy_name",
    "backend_review_enabled",
    "virtual_uav_count",
    "degradation_scenario",
    "split",
    "codec",
    "img_h",
    "img_w",
    "device",
    "e2e_total_ms",
    "backend_review_ms",
    "payload_json_bytes",
    "payload_feature_compressed_bytes",
    "transmission_payload_bytes",
    "candidate_num_det",
    "candidate_detections_json",
    "review_cluster_json",
]


SUMMARY_FIELDS = [
    "sender_device_id",
    "network_profile",
    "resolution",
    "action_id",
    "action_name",
    "strategy_id",
    "split",
    "codec",
    "backend_review_enabled",
    "degradation_scenario",
    "n_rows",
    "mean_latency_ms",
    "mean_payload_bytes",
    "mean_num_det",
    "quality_overall_f1",
    "quality_overall_recall",
    "quality_small_recall",
    "quality_small_ap50",
    "quality_medium_recall",
    "quality_large_recall",
]


def _parse_degradation_scenario(text: str) -> str:
    scenario = str(text)
    if is_supported_degradation_scenario(scenario):
        return scenario
    supported = ", ".join(SUPPORTED_DEGRADATION_SCENARIOS)
    raise argparse.ArgumentTypeError(
        f"Unsupported degradation scenario: {scenario!r}. "
        f"Use one of [{supported}], blur_kXX, or fog_sXXX."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bbox/proposal/split backend review experiment.")
    parser.add_argument("--image-dir", type=Path, required=True, help="Input image directory.")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "yolov8n.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sender-device-id", type=str, default="local_device")
    parser.add_argument("--receiver-device-id", type=str, default="backend_uav")
    parser.add_argument("--network-profile", type=str, default="none")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument(
        "--degradation-scenario",
        type=_parse_degradation_scenario,
        default="clean",
        help=(
            "Input degradation applied after crop/resize. 'mixed' uses different deterministic "
            "degradations per virtual UAV view. Parameterized names blur_kXX and fog_sXXX are "
            "also supported, for example blur_k07 or fog_s050."
        ),
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--split-conf-thres", type=float, default=0.10)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--splits", nargs="*", default=["p3", "p4", "p5"])
    parser.add_argument("--codecs", nargs="*", default=["fp16", "int8", "int4"])
    parser.add_argument("--skip-split", action="store_true", help="Only run B0/B1/B2; useful for smoke tests.")
    parser.add_argument("--cluster-iou-thres", type=float, default=0.3)
    parser.add_argument("--center-dist-diag-factor", type=float, default=0.5)
    parser.add_argument("--review-final-score-thres", type=float, default=0.25)
    parser.add_argument("--review-multi-source-score-thres", type=float, default=0.15)
    parser.add_argument("--review-min-support-sources", type=int, default=2)
    parser.add_argument("--support-bonus-per-extra-source", type=float, default=0.05)
    parser.add_argument(
        "--augment-conflict-iou-thres",
        type=float,
        default=0.5,
        help="IoU above which a reviewed candidate is treated as already covered by the base result.",
    )
    parser.add_argument(
        "--b2-action-id",
        type=str,
        default="B2",
        help="Action id used for proposal-rich backend review output rows.",
    )
    parser.add_argument(
        "--b2-action-name",
        type=str,
        default="proposal_rich_backend_review",
        help="Action name used for proposal-rich backend review output rows.",
    )
    parser.add_argument(
        "--use-b2-recall-action-id",
        action="store_true",
        help="Force proposal-rich backend review rows to use B2_RECALL/proposal_rich_backend_review_recall_first.",
    )
    parser.add_argument(
        "--b3-action-id",
        type=str,
        default="B3",
        help="Action id used for proposal-rich backend augment output rows.",
    )
    parser.add_argument(
        "--b3-action-name",
        type=str,
        default="proposal_rich_backend_augment",
        help="Action name used for proposal-rich backend augment output rows.",
    )
    parser.add_argument(
        "--use-b3-tuned-action-id",
        action="store_true",
        help="Force proposal-rich backend augment rows to use B3_TUNED/proposal_rich_backend_augment_tuned.",
    )
    parser.add_argument("--enable-roi-fallback", action="store_true", help="Enable B4 ROI feature fallback on top of B3.")
    parser.add_argument("--roi-split-name", type=str, default="p3")
    parser.add_argument("--roi-feature-codec-mode", choices=["fp16", "int8", "int4"], default="fp16")
    parser.add_argument("--roi-pool-size", type=int, default=7)
    parser.add_argument("--roi-trigger-score-min", type=float, default=0.75)
    parser.add_argument("--roi-trigger-score-max", type=float, default=0.90)
    parser.add_argument("--roi-trigger-max-area-ratio", type=float, default=0.01)
    parser.add_argument("--roi-max-requests-per-image", type=int, default=4)
    parser.add_argument("--roi-geom-weight", type=float, default=0.60)
    parser.add_argument("--roi-feature-weight", type=float, default=0.40)
    parser.add_argument("--roi-accept-score-thres", type=float, default=0.78)
    parser.add_argument("--roi-rescue-score-min", type=float, default=0.60)
    parser.add_argument("--roi-rescue-accept-score-thres", type=float, default=0.82)
    parser.add_argument("--roi-rescue-min-feature-similarity", type=float, default=0.88)
    parser.add_argument("--roi-duplicate-overlap-iou", type=float, default=0.20)
    parser.add_argument("--roi-duplicate-base-similarity-thres", type=float, default=0.97)
    parser.add_argument("--roi-duplicate-max-candidate-score", type=float, default=0.88)
    parser.add_argument("--roi-feature-score-boost", type=float, default=0.12)
    parser.add_argument("--roi-support-score-boost-per-extra-source", type=float, default=0.03)
    parser.add_argument("--roi-small-box-score-boost", type=float, default=0.02)
    parser.add_argument("--roi-duplicate-score-penalty", type=float, default=0.10)
    parser.add_argument("--roi-action-id", type=str, default="B4")
    parser.add_argument("--roi-action-name", type=str, default="proposal_rich_backend_augment_roi_fallback")
    parser.add_argument("--gt-yolo-dir", type=Path, default=None, help="Optional YOLO GT root for automatic evaluation.")
    parser.add_argument("--gt-coco", type=Path, default=None, help="Optional COCO GT json for automatic evaluation.")
    parser.add_argument("--gt-split", type=str, default="train")
    parser.add_argument("--gt-category-id", type=int, default=0)
    parser.add_argument("--pred-class-id", type=int, default=2)
    parser.add_argument(
        "--target-class-id",
        type=int,
        default=None,
        help="Class id to transmit and review. Defaults to --pred-class-id. Use -1 to keep all classes.",
    )
    parser.add_argument(
        "--target-class-ids",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional class ids to transmit and review as one target semantic. "
            "Overrides --target-class-id and is passed through to scale-aware evaluation."
        ),
    )
    parser.add_argument("--eval-score-thres", type=float, default=0.25)
    parser.add_argument("--eval-iou-thres", type=float, default=0.5)
    parser.add_argument("--ext", nargs="*", default=list(COMMON_IMAGE_EXTS))
    return parser.parse_args()


def _resolve_device_arg(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def _ensure_cuda_sync(device: str | torch.device) -> None:
    target = torch.device(device)
    if target.type == "cuda":
        torch.cuda.synchronize(target)


def _resolve_b3_action(args: argparse.Namespace) -> tuple[str, str]:
    if args.use_b3_tuned_action_id:
        return "B3_TUNED", "proposal_rich_backend_augment_tuned"
    return str(args.b3_action_id), str(args.b3_action_name)


def _resolve_b2_action(args: argparse.Namespace) -> tuple[str, str]:
    if args.use_b2_recall_action_id:
        return "B2_RECALL", "proposal_rich_backend_review_recall_first"
    return str(args.b2_action_id), str(args.b2_action_name)


def _resolve_extensions(exts: Iterable[str]) -> Tuple[str, ...]:
    cleaned: List[str] = []
    for ext in exts:
        item = ext.strip().lower()
        if not item:
            continue
        if not item.startswith("."):
            item = "." + item
        cleaned.append(item)
    return tuple(sorted(set(cleaned)))


def _list_images(image_dir: Path, exts: Tuple[str, ...]) -> List[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"image-dir not found: {image_dir}")
    return [child for child in sorted(image_dir.iterdir()) if child.is_file() and child.suffix.lower() in exts]


def _view_transforms(img_w: int, img_h: int) -> Tuple[CropTransform, ...]:
    w = float(img_w)
    h = float(img_h)
    center = (0.05 * w, 0.05 * h, 0.95 * w, 0.95 * h)
    shifted = (0.10 * w, 0.05 * h, 1.00 * w, 0.95 * h)
    return (
        CropTransform("uav_identity", (0.0, 0.0, w, h), img_w, img_h, img_w, img_h),
        CropTransform("uav_center_crop_090", center, img_w, img_h, img_w, img_h),
        CropTransform("uav_shifted_crop_090", shifted, img_w, img_h, img_w, img_h),
    )


def _preprocess_view(
    image_path: Path,
    transform: CropTransform,
    *,
    device: torch.device,
    degradation_scenario: str,
) -> tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    base = cv2.resize(bgr, (transform.base_width, transform.base_height), interpolation=cv2.INTER_LINEAR)
    x1, y1, x2, y2 = [int(round(v)) for v in transform.crop_xyxy]
    x1 = max(0, min(x1, transform.base_width - 1))
    y1 = max(0, min(y1, transform.base_height - 1))
    x2 = max(x1 + 1, min(x2, transform.base_width))
    y2 = max(y1 + 1, min(y2, transform.base_height))
    crop = base[y1:y2, x1:x2]
    view = cv2.resize(crop, (transform.view_width, transform.view_height), interpolation=cv2.INTER_LINEAR)
    view = apply_degradation(view, scenario=degradation_scenario, view_id=transform.view_id)
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
    tensor = tensor.unsqueeze(0).to(device, non_blocking=True)
    _ensure_cuda_sync(device)
    t1 = time.perf_counter()
    return tensor, (t1 - t0) * 1000.0


def _detections_to_candidates(det: DetectionSet, *, source_id: str) -> Tuple[CandidateBox, ...]:
    out: List[CandidateBox] = []
    boxes = det.boxes_xyxy.detach().cpu().tolist()
    scores = det.scores.detach().cpu().tolist()
    classes = det.classes.detach().cpu().tolist()
    for box, score, cls_id in zip(boxes, scores, classes):
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(CandidateBox(box=(x1, y1, x2, y2), score=float(score), class_id=int(cls_id), source_id=source_id))
    return tuple(out)


def _resolve_target_class_ids(args: argparse.Namespace) -> set[int] | None:
    if args.target_class_ids is not None:
        values = {int(value) for value in args.target_class_ids}
        return None if any(value < 0 for value in values) else values
    value = args.pred_class_id if args.target_class_id is None else int(args.target_class_id)
    return None if int(value) < 0 else {int(value)}


def _filter_candidates_by_class(
    candidates: Sequence[CandidateBox],
    *,
    target_class_ids: set[int] | None,
) -> Tuple[CandidateBox, ...]:
    if target_class_ids is None:
        return tuple(candidates)
    return tuple(item for item in candidates if int(item.class_id) in target_class_ids)


def _postprocess_candidates(
    raw_output: Any,
    *,
    source_id: str,
    transform: CropTransform,
    conf_thres: float,
    nms_iou_thres: float,
    max_det: int,
    num_classes: int,
    target_class_ids: set[int] | None,
) -> tuple[Tuple[CandidateBox, ...], float]:
    t0 = time.perf_counter()
    detections = postprocess_raw_output(
        raw_output,
        conf_thres=conf_thres,
        iou_thres=nms_iou_thres,
        nc=num_classes,
        max_det=max_det,
        img_h=transform.view_height,
        img_w=transform.view_width,
    )
    candidates = transform_candidates_to_base(
        _filter_candidates_by_class(
            _detections_to_candidates(detections, source_id=source_id),
            target_class_ids=target_class_ids,
        ),
        transform,
    )
    t1 = time.perf_counter()
    return candidates, (t1 - t0) * 1000.0


def _mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return statistics.mean(vals) if vals else float("nan")


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _format_float(value: Any) -> str:
    val = _finite_float(value)
    if not math.isfinite(val):
        return ""
    return f"{val:.6f}"


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    device = torch.device(_resolve_device_arg(args.device))
    images = _list_images(args.image_dir.expanduser().resolve(), _resolve_extensions(args.ext))
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise RuntimeError(f"No images found under {args.image_dir}")

    executor = YoloSplitExecutor(model_path=args.weights.expanduser().resolve(), device=device)
    codec = SplitPayloadCodecV1(default_mode="fp16")
    num_classes = len(executor.wrapper.model.names)
    views = _view_transforms(args.img_w, args.img_h)
    target_class_ids = _resolve_target_class_ids(args)

    rows: List[Dict[str, Any]] = []
    for image_path in images:
        for transform in views:
            for _ in range(args.warmup):
                tensor, _ = _preprocess_view(
                    image_path,
                    transform,
                    device=executor.device,
                    degradation_scenario=args.degradation_scenario,
                )
                raw_output = executor.forward_end_to_end_raw(tensor)
                _ = postprocess_raw_output(
                    raw_output,
                    conf_thres=args.bbox_conf_thres,
                    iou_thres=args.nms_iou_thres,
                    nc=num_classes,
                    max_det=args.max_det,
                    img_h=args.img_h,
                    img_w=args.img_w,
                )
                _ = postprocess_raw_output(
                    raw_output,
                    conf_thres=args.proposal_conf_thres,
                    iou_thres=args.nms_iou_thres,
                    nc=num_classes,
                    max_det=args.proposal_max_det,
                    img_h=args.img_h,
                    img_w=args.img_w,
                )

        for run_idx in range(args.runs):
            for transform in views:
                tensor, preprocess_ms = _preprocess_view(
                    image_path,
                    transform,
                    device=executor.device,
                    degradation_scenario=args.degradation_scenario,
                )
                _ensure_cuda_sync(executor.device)
                t0 = time.perf_counter()
                raw_output = executor.forward_end_to_end_raw(tensor)
                _ensure_cuda_sync(executor.device)
                t1 = time.perf_counter()
                full_infer_ms = (t1 - t0) * 1000.0
                roi_feature_payload = None
                roi_prefix_ms = 0.0
                if args.enable_roi_fallback:
                    prefix_out = executor.forward_to_split(tensor, split_name=args.roi_split_name, detach=True, clone=False)
                    roi_feature_payload = prefix_out["payload"]
                    roi_prefix_ms = float(prefix_out["uav_pre_ms"])

                for spec in (
                    ("B0", "bbox_only", "bbox_only_post_nms", args.bbox_conf_thres, args.max_det),
                    ("B1", "proposal_rich", "proposal_rich_low_conf", args.proposal_conf_thres, args.proposal_max_det),
                ):
                    action_id, representation_id, name, conf_thres, max_det = spec
                    candidates, post_ms = _postprocess_candidates(
                        raw_output,
                        source_id=transform.view_id,
                        transform=transform,
                        conf_thres=conf_thres,
                        nms_iou_thres=args.nms_iou_thres,
                        max_det=max_det,
                        num_classes=num_classes,
                        target_class_ids=target_class_ids,
                    )
                    det_json = candidates_to_json(candidates)
                    payload_bytes = len(det_json.encode("utf-8"))
                    rows.append(
                        {
                            "sender_device_id": args.sender_device_id,
                            "receiver_device_id": args.receiver_device_id,
                            "network_profile": args.network_profile,
                            "image_name": image_path.name,
                            "image_path": str(image_path),
                            "run_idx": run_idx,
                            "virtual_uav_id": transform.view_id,
                            "view_kind": transform.view_id,
                            "view_crop_xyxy": json.dumps(list(transform.crop_xyxy)),
                            "degradation_scenario": args.degradation_scenario,
                            "view_degradation": scenario_for_view(args.degradation_scenario, view_id=transform.view_id),
                            "strategy_id": action_id,
                            "strategy_name": name,
                            "action_id": action_id,
                            "action_name": name,
                            "representation_id": representation_id,
                            "representation_name": name,
                            "split": "",
                            "codec": "",
                            "device": str(executor.device),
                            "img_h": args.img_h,
                            "img_w": args.img_w,
                            "conf_thres": conf_thres,
                            "nms_iou_thres": args.nms_iou_thres,
                            "max_det": max_det,
                            "preprocess_ms_sender": preprocess_ms,
                            "prefix_ms_sender": 0.0,
                            "compress_ms_sender": 0.0,
                            "decompress_ms_receiver": 0.0,
                            "infer_ms_receiver": full_infer_ms,
                            "post_ms_receiver": post_ms,
                            "e2e_total_ms": preprocess_ms + full_infer_ms + post_ms,
                            "payload_json_bytes": payload_bytes,
                            "payload_feature_raw_bytes": 0,
                            "payload_feature_compressed_bytes": 0,
                            "transmission_payload_bytes": payload_bytes,
                            "payload_layers": "",
                            "candidate_num_det": len(candidates),
                            "candidate_detections_json": det_json,
                            "_crop_transform_obj": transform,
                        }
                    )
                    if args.enable_roi_fallback and action_id == "B1":
                        rows[-1]["_roi_feature_payload"] = roi_feature_payload
                        rows[-1]["_roi_prefix_ms_sender"] = roi_prefix_ms

                if args.skip_split:
                    continue

                for split_name in args.splits:
                    prefix_out = executor.forward_to_split(tensor, split_name=split_name, detach=True, clone=False)
                    for codec_name in args.codecs:
                        codec_out = codec.roundtrip(
                            prefix_out["payload"],
                            mode=codec_name,
                            device=executor.device,
                            measure_time=True,
                        )
                        suffix_out = executor.forward_from_split(
                            split_name=split_name,
                            payload=codec_out["recovered_payload"],
                            move_payload_to_device=False,
                        )
                        candidates, post_ms = _postprocess_candidates(
                            suffix_out["raw_output"],
                            source_id=transform.view_id,
                            transform=transform,
                            conf_thres=args.split_conf_thres,
                            nms_iou_thres=args.nms_iou_thres,
                            max_det=args.proposal_max_det,
                            num_classes=num_classes,
                            target_class_ids=target_class_ids,
                        )
                        det_json = candidates_to_json(candidates)
                        compressed_bytes = int(codec_out["total_compressed_bytes"])
                        rows.append(
                            {
                                "sender_device_id": args.sender_device_id,
                                "receiver_device_id": args.receiver_device_id,
                                "network_profile": args.network_profile,
                                "image_name": image_path.name,
                                "image_path": str(image_path),
                                "run_idx": run_idx,
                                "virtual_uav_id": transform.view_id,
                                "view_kind": transform.view_id,
                                "view_crop_xyxy": json.dumps(list(transform.crop_xyxy)),
                                "degradation_scenario": args.degradation_scenario,
                                "view_degradation": scenario_for_view(args.degradation_scenario, view_id=transform.view_id),
                                "strategy_id": f"S0_{split_name}_{codec_name}",
                                "strategy_name": f"split_{split_name}_{codec_name}",
                                "action_id": f"S0_{split_name}_{codec_name}",
                                "action_name": f"split_{split_name}_{codec_name}",
                                "representation_id": "split_feature",
                                "representation_name": "split_feature_original_head",
                                "split": split_name,
                                "codec": codec_name,
                                "device": str(executor.device),
                                "img_h": args.img_h,
                                "img_w": args.img_w,
                                "conf_thres": args.split_conf_thres,
                                "nms_iou_thres": args.nms_iou_thres,
                                "max_det": args.proposal_max_det,
                                "preprocess_ms_sender": preprocess_ms,
                                "prefix_ms_sender": prefix_out["uav_pre_ms"],
                                "compress_ms_sender": codec_out["compress_ms"] or 0.0,
                                "decompress_ms_receiver": codec_out["decompress_ms"] or 0.0,
                                "infer_ms_receiver": suffix_out["edge_post_ms"],
                                "post_ms_receiver": post_ms,
                                "e2e_total_ms": (
                                    preprocess_ms
                                    + float(prefix_out["uav_pre_ms"])
                                    + float(codec_out["compress_ms"] or 0.0)
                                    + float(codec_out["decompress_ms"] or 0.0)
                                    + float(suffix_out["edge_post_ms"])
                                    + post_ms
                                ),
                                "payload_json_bytes": len(det_json.encode("utf-8")),
                                "payload_feature_raw_bytes": int(codec_out["total_raw_bytes"]),
                                "payload_feature_compressed_bytes": compressed_bytes,
                                "transmission_payload_bytes": compressed_bytes,
                                "payload_layers": ",".join(str(v) for v in prefix_out["payload_layers"]),
                                "candidate_num_det": len(candidates),
                                "candidate_detections_json": det_json,
                            }
                        )

    return rows


def _group_candidate_rows(rows: Sequence[Dict[str, Any]]) -> Dict[tuple[str, str, int], List[Dict[str, Any]]]:
    grouped: Dict[tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["image_name"]), str(row["strategy_id"]), int(row["run_idx"]))].append(row)
    return grouped


def _identity_row(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any] | None:
    for row in rows:
        if row.get("virtual_uav_id") == "uav_identity":
            return row
    return rows[0] if rows else None


def _make_raw_review_row(row: Dict[str, Any], *, action_id: str, action_name: str) -> Dict[str, Any]:
    return {
        "sender_device_id": row["sender_device_id"],
        "receiver_device_id": row["receiver_device_id"],
        "network_profile": row["network_profile"],
        "action_id": action_id,
        "action_name": action_name,
        "reference_action_id": action_id,
        "image_name": row["image_name"],
        "run_idx": row["run_idx"],
        "strategy_id": action_id,
        "strategy_name": action_name,
        "backend_review_enabled": False,
        "virtual_uav_count": 1,
        "degradation_scenario": row.get("degradation_scenario", "clean"),
        "split": row.get("split", ""),
        "codec": row.get("codec", ""),
        "img_h": row["img_h"],
        "img_w": row["img_w"],
        "device": row["device"],
        "e2e_total_ms": row["e2e_total_ms"],
        "backend_review_ms": 0.0,
        "payload_json_bytes": row["transmission_payload_bytes"],
        "payload_feature_compressed_bytes": row["payload_feature_compressed_bytes"],
        "transmission_payload_bytes": row["transmission_payload_bytes"],
        "candidate_num_det": row["candidate_num_det"],
        "candidate_detections_json": row["candidate_detections_json"],
        "review_cluster_json": "",
    }


def _make_reviewed_row(
    rows: Sequence[Dict[str, Any]],
    *,
    action_id: str,
    action_name: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if not rows:
        raise ValueError("rows must not be empty")
    candidates: List[CandidateBox] = []
    for row in rows:
        candidates.extend(parse_detection_json(row.get("candidate_detections_json", ""), source_id=str(row["virtual_uav_id"])))

    t0 = time.perf_counter()
    reviewed = review_candidates(
        tuple(candidates),
        cluster_iou_thres=args.cluster_iou_thres,
        center_dist_diag_factor=args.center_dist_diag_factor,
        final_score_thres=args.review_final_score_thres,
        multi_source_score_thres=args.review_multi_source_score_thres,
        min_support_sources=args.review_min_support_sources,
        support_bonus_per_extra_source=args.support_bonus_per_extra_source,
    )
    t1 = time.perf_counter()
    review_ms = (t1 - t0) * 1000.0
    det_json = candidates_to_json(reviewed)
    first = rows[0]
    source_latency_ms = max(_finite_float(row["e2e_total_ms"]) for row in rows)
    payload_total = sum(int(float(row["transmission_payload_bytes"])) for row in rows)
    feature_payload = sum(int(float(row.get("payload_feature_compressed_bytes") or 0)) for row in rows)
    return {
        "sender_device_id": first["sender_device_id"],
        "receiver_device_id": first["receiver_device_id"],
        "network_profile": first["network_profile"],
        "action_id": action_id,
        "action_name": action_name,
        "reference_action_id": first["strategy_id"],
        "image_name": first["image_name"],
        "run_idx": first["run_idx"],
        "strategy_id": action_id,
        "strategy_name": action_name,
        "backend_review_enabled": True,
        "virtual_uav_count": len({str(row["virtual_uav_id"]) for row in rows}),
        "degradation_scenario": first.get("degradation_scenario", "clean"),
        "split": first.get("split", ""),
        "codec": first.get("codec", ""),
        "img_h": first["img_h"],
        "img_w": first["img_w"],
        "device": first["device"],
        "e2e_total_ms": source_latency_ms + review_ms,
        "backend_review_ms": review_ms,
        "payload_json_bytes": payload_total,
        "payload_feature_compressed_bytes": feature_payload,
        "transmission_payload_bytes": payload_total,
        "candidate_num_det": len(reviewed),
        "candidate_detections_json": det_json,
        "review_cluster_json": json.dumps(
            [
                {
                    "support_count": item.support_count,
                    "member_count": item.member_count,
                    "source_ids": list(item.source_ids),
                    "score": item.score,
                    "class_id": item.class_id,
                }
                for item in reviewed
            ],
            ensure_ascii=False,
        ),
    }


def _make_augmented_row(
    base_row: Dict[str, Any],
    proposal_rows: Sequence[Dict[str, Any]],
    *,
    action_id: str,
    action_name: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    base_candidates = parse_detection_json(
        base_row.get("candidate_detections_json", ""),
        source_id=str(base_row.get("virtual_uav_id", "uav_identity")),
    )
    proposal_candidates: List[CandidateBox] = []
    for row in proposal_rows:
        proposal_candidates.extend(
            parse_detection_json(row.get("candidate_detections_json", ""), source_id=str(row["virtual_uav_id"]))
        )

    t0 = time.perf_counter()
    augmented = augment_candidates(
        base_candidates,
        tuple(proposal_candidates),
        cluster_iou_thres=args.cluster_iou_thres,
        center_dist_diag_factor=args.center_dist_diag_factor,
        multi_source_score_thres=args.review_multi_source_score_thres,
        min_support_sources=args.review_min_support_sources,
        support_bonus_per_extra_source=args.support_bonus_per_extra_source,
        conflict_iou_thres=args.augment_conflict_iou_thres,
    )
    t1 = time.perf_counter()
    review_ms = (t1 - t0) * 1000.0

    det_json = candidates_to_json(augmented)
    proposal_latency_ms = max(_finite_float(row["e2e_total_ms"]) for row in proposal_rows) if proposal_rows else 0.0
    source_latency_ms = max(_finite_float(base_row["e2e_total_ms"]), proposal_latency_ms)
    payload_total = sum(int(float(row["transmission_payload_bytes"])) for row in proposal_rows)
    feature_payload = sum(int(float(row.get("payload_feature_compressed_bytes") or 0)) for row in proposal_rows)
    additions = max(0, len(augmented) - len(base_candidates))

    return {
        "sender_device_id": base_row["sender_device_id"],
        "receiver_device_id": base_row["receiver_device_id"],
        "network_profile": base_row["network_profile"],
        "action_id": action_id,
        "action_name": action_name,
        "reference_action_id": base_row["strategy_id"],
        "image_name": base_row["image_name"],
        "run_idx": base_row["run_idx"],
        "strategy_id": action_id,
        "strategy_name": action_name,
        "backend_review_enabled": True,
        "virtual_uav_count": len({str(row["virtual_uav_id"]) for row in proposal_rows}),
        "degradation_scenario": base_row.get("degradation_scenario", "clean"),
        "split": base_row.get("split", ""),
        "codec": base_row.get("codec", ""),
        "img_h": base_row["img_h"],
        "img_w": base_row["img_w"],
        "device": base_row["device"],
        "e2e_total_ms": source_latency_ms + review_ms,
        "backend_review_ms": review_ms,
        "payload_json_bytes": payload_total,
        "payload_feature_compressed_bytes": feature_payload,
        "transmission_payload_bytes": payload_total,
        "candidate_num_det": len(augmented),
        "candidate_detections_json": det_json,
        "review_cluster_json": json.dumps(
            {
                "mode": "augment",
                "base_count": len(base_candidates),
                "final_count": len(augmented),
                "added_count": additions,
                "min_support_sources": args.review_min_support_sources,
                "multi_source_score_thres": args.review_multi_source_score_thres,
                "conflict_iou_thres": args.augment_conflict_iou_thres,
            },
            ensure_ascii=False,
        ),
    }


def _make_roi_fallback_row(
    base_row: Dict[str, Any],
    proposal_rows: Sequence[Dict[str, Any]],
    *,
    action_id: str,
    action_name: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    base_candidates = parse_detection_json(
        base_row.get("candidate_detections_json", ""),
        source_id=str(base_row.get("virtual_uav_id", "uav_identity")),
    )
    proposal_candidates: List[CandidateBox] = []
    source_feature_records: Dict[str, RoiSourceFeatureRecord] = {}
    proposal_payload_total = 0
    for row in proposal_rows:
        source_id = str(row["virtual_uav_id"])
        proposal_candidates.extend(
            parse_detection_json(row.get("candidate_detections_json", ""), source_id=source_id)
        )
        proposal_payload_total += int(float(row["transmission_payload_bytes"]))
        roi_payload = row.get("_roi_feature_payload")
        crop_transform = row.get("_crop_transform_obj")
        if roi_payload is None or crop_transform is None:
            continue
        source_feature_records[source_id] = RoiSourceFeatureRecord(
            source_id=source_id,
            payload=roi_payload,
            transform=crop_transform,
            prefix_ms_sender=float(row.get("_roi_prefix_ms_sender") or 0.0),
        )

    t0 = time.perf_counter()
    fallback = roi_feature_fallback_candidates(
        base_candidates,
        tuple(proposal_candidates),
        source_feature_records=source_feature_records,
        image_width=int(base_row["img_w"]),
        image_height=int(base_row["img_h"]),
        cluster_iou_thres=args.cluster_iou_thres,
        center_dist_diag_factor=args.center_dist_diag_factor,
        multi_source_score_thres=args.review_multi_source_score_thres,
        min_support_sources=args.review_min_support_sources,
        support_bonus_per_extra_source=args.support_bonus_per_extra_source,
        conflict_iou_thres=args.augment_conflict_iou_thres,
        trigger_score_min=args.roi_trigger_score_min,
        trigger_score_max=args.roi_trigger_score_max,
        trigger_max_area_ratio=args.roi_trigger_max_area_ratio,
        feature_codec_mode=args.roi_feature_codec_mode,
        pool_size=args.roi_pool_size,
        geom_weight=args.roi_geom_weight,
        feature_weight=args.roi_feature_weight,
        accept_score_thres=args.roi_accept_score_thres,
        max_requests_per_image=args.roi_max_requests_per_image,
        rescue_score_min=args.roi_rescue_score_min,
        rescue_accept_score_thres=args.roi_rescue_accept_score_thres,
        rescue_min_feature_similarity=args.roi_rescue_min_feature_similarity,
        duplicate_overlap_iou=args.roi_duplicate_overlap_iou,
        duplicate_base_similarity_thres=args.roi_duplicate_base_similarity_thres,
        duplicate_max_candidate_score=args.roi_duplicate_max_candidate_score,
        feature_score_boost=args.roi_feature_score_boost,
        support_score_boost_per_extra_source=args.roi_support_score_boost_per_extra_source,
        small_box_score_boost=args.roi_small_box_score_boost,
        duplicate_score_penalty=args.roi_duplicate_score_penalty,
    )
    t1 = time.perf_counter()
    review_ms = (t1 - t0) * 1000.0

    det_json = candidates_to_json(fallback.merged_candidates)
    proposal_latency_ms = 0.0
    if proposal_rows:
        proposal_latency_ms = max(
            _finite_float(row["e2e_total_ms"]) + _finite_float(row.get("_roi_prefix_ms_sender") or 0.0)
            for row in proposal_rows
        )
    source_latency_ms = max(_finite_float(base_row["e2e_total_ms"]), proposal_latency_ms)
    payload_total = proposal_payload_total + int(fallback.roi_payload_bytes)

    return {
        "sender_device_id": base_row["sender_device_id"],
        "receiver_device_id": base_row["receiver_device_id"],
        "network_profile": base_row["network_profile"],
        "action_id": action_id,
        "action_name": action_name,
        "reference_action_id": base_row["strategy_id"],
        "image_name": base_row["image_name"],
        "run_idx": base_row["run_idx"],
        "strategy_id": action_id,
        "strategy_name": action_name,
        "backend_review_enabled": True,
        "virtual_uav_count": len({str(row["virtual_uav_id"]) for row in proposal_rows}),
        "degradation_scenario": base_row.get("degradation_scenario", "clean"),
        "split": base_row.get("split", ""),
        "codec": args.roi_feature_codec_mode,
        "img_h": base_row["img_h"],
        "img_w": base_row["img_w"],
        "device": base_row["device"],
        "e2e_total_ms": source_latency_ms + review_ms,
        "backend_review_ms": review_ms,
        "payload_json_bytes": proposal_payload_total,
        "payload_feature_compressed_bytes": int(fallback.roi_payload_bytes),
        "transmission_payload_bytes": payload_total,
        "candidate_num_det": len(fallback.merged_candidates),
        "candidate_detections_json": det_json,
        "review_cluster_json": json.dumps(
            {
                "mode": "roi_fallback",
                "base_count": len(base_candidates),
                "final_count": len(fallback.merged_candidates),
                "roi_request_count": fallback.roi_request_count,
                "roi_source_packet_count": fallback.roi_source_packet_count,
                "roi_payload_bytes": fallback.roi_payload_bytes,
                "reviewed_uncertain_count": fallback.reviewed_uncertain_count,
                "kept_uncertain_count": fallback.kept_uncertain_count,
                "dropped_uncertain_count": fallback.dropped_uncertain_count,
                "rescued_candidate_count": fallback.rescued_candidate_count,
                "suppressed_duplicate_count": fallback.suppressed_duplicate_count,
                "mean_feature_similarity": fallback.mean_feature_similarity,
                "mean_base_similarity": fallback.mean_base_similarity,
                "trigger_score_min": args.roi_trigger_score_min,
                "trigger_score_max": args.roi_trigger_score_max,
                "trigger_max_area_ratio": args.roi_trigger_max_area_ratio,
                "feature_codec_mode": args.roi_feature_codec_mode,
                "pool_size": args.roi_pool_size,
                "geom_weight": args.roi_geom_weight,
                "feature_weight": args.roi_feature_weight,
                "accept_score_thres": args.roi_accept_score_thres,
                "max_requests_per_image": args.roi_max_requests_per_image,
                "rescue_score_min": args.roi_rescue_score_min,
                "rescue_accept_score_thres": args.roi_rescue_accept_score_thres,
                "rescue_min_feature_similarity": args.roi_rescue_min_feature_similarity,
                "duplicate_overlap_iou": args.roi_duplicate_overlap_iou,
                "duplicate_base_similarity_thres": args.roi_duplicate_base_similarity_thres,
                "duplicate_max_candidate_score": args.roi_duplicate_max_candidate_score,
                "feature_score_boost": args.roi_feature_score_boost,
                "support_score_boost_per_extra_source": args.roi_support_score_boost_per_extra_source,
                "small_box_score_boost": args.roi_small_box_score_boost,
                "duplicate_score_penalty": args.roi_duplicate_score_penalty,
                "rule_version": "roi_fallback_v2",
            },
            ensure_ascii=False,
        ),
    }


def _build_backend_review_rows(candidate_rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    grouped = _group_candidate_rows(candidate_rows)
    out: List[Dict[str, Any]] = []
    b2_action_id, b2_action_name = _resolve_b2_action(args)
    b3_action_id, b3_action_name = _resolve_b3_action(args)

    image_runs = sorted({(image_name, run_idx) for image_name, _, run_idx in grouped.keys()})
    for image_name, run_idx in image_runs:
        b0_rows = grouped.get((image_name, "B0", run_idx), [])
        b1_rows = grouped.get((image_name, "B1", run_idx), [])
        b0_identity = _identity_row(b0_rows)
        b1_identity = _identity_row(b1_rows)
        if b0_identity is not None:
            out.append(_make_raw_review_row(b0_identity, action_id="B0", action_name="bbox_only_post_nms"))
        if b1_identity is not None:
            out.append(_make_raw_review_row(b1_identity, action_id="B1", action_name="proposal_rich_low_conf"))
            out.append(
                _make_reviewed_row(
                    b1_rows,
                    action_id=b2_action_id,
                    action_name=b2_action_name,
                    args=args,
                )
            )
        if b0_identity is not None and b1_rows:
            out.append(
                _make_augmented_row(
                    b0_identity,
                    b1_rows,
                    action_id=b3_action_id,
                    action_name=b3_action_name,
                    args=args,
                )
            )
            if args.enable_roi_fallback:
                out.append(
                    _make_roi_fallback_row(
                        b0_identity,
                        b1_rows,
                        action_id=str(args.roi_action_id),
                        action_name=str(args.roi_action_name),
                        args=args,
                    )
                )

        for split_name in args.splits:
            for codec_name in args.codecs:
                base_strategy = f"S0_{split_name}_{codec_name}"
                split_rows = grouped.get((image_name, base_strategy, run_idx), [])
                identity = _identity_row(split_rows)
                if identity is None:
                    continue
                out.append(
                    _make_raw_review_row(
                        identity,
                        action_id=base_strategy,
                        action_name=f"split_{split_name}_{codec_name}_original_head",
                    )
                )
                out.append(
                    _make_reviewed_row(
                        split_rows,
                        action_id=f"S1_{split_name}_{codec_name}",
                        action_name=f"split_{split_name}_{codec_name}_backend_fusion",
                        args=args,
                    )
                )
                out.append(
                    _make_augmented_row(
                        identity,
                        split_rows,
                        action_id=f"S2_{split_name}_{codec_name}",
                        action_name=f"split_{split_name}_{codec_name}_backend_augment",
                        args=args,
                    )
                )
    return out


def _run_scale_eval_if_requested(args: argparse.Namespace, review_csv: Path, output_csv: Path) -> bool:
    if args.gt_yolo_dir is None and args.gt_coco is None:
        return False
    if args.gt_yolo_dir is not None and args.gt_coco is not None:
        raise ValueError("Use only one of --gt-yolo-dir or --gt-coco.")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_phase2_scale_aware_gt.py"),
        "--detail-csv",
        str(review_csv),
        "--candidate-json-column",
        "candidate_detections_json",
        "--pred-class-id",
        str(args.pred_class_id),
        "--gt-category-id",
        str(args.gt_category_id),
        "--score-thres",
        str(args.eval_score_thres),
        "--iou-thres",
        str(args.eval_iou_thres),
        "--output-csv",
        str(output_csv),
    ]
    if args.target_class_ids is not None:
        eval_pred_class_ids = [str(int(value)) for value in args.target_class_ids if int(value) >= 0]
        if eval_pred_class_ids:
            cmd.extend(["--pred-class-ids", *eval_pred_class_ids])
    if args.gt_yolo_dir is not None:
        cmd.extend(["--gt-yolo-dir", str(args.gt_yolo_dir), "--gt-split", str(args.gt_split)])
    else:
        cmd.extend(["--gt-coco", str(args.gt_coco)])
    subprocess.run(cmd, check=True)
    return True


def _load_scale_quality(path: Path) -> Dict[tuple[str, str], Dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {
            (str(row.get("action_id", "")), str(row.get("action_name", ""))): row
            for row in csv.DictReader(fh)
        }


def _build_summary(review_rows: Sequence[Dict[str, Any]], scale_csv: Path) -> List[Dict[str, Any]]:
    quality_by_key = _load_scale_quality(scale_csv)
    grouped: Dict[tuple[str, str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in review_rows:
        resolution = f"{row['img_h']}x{row['img_w']}"
        key = (
            str(row["sender_device_id"]),
            str(row["network_profile"]),
            resolution,
            str(row["action_id"]),
            str(row["action_name"]),
            str(row.get("backend_review_enabled", "")),
            str(row.get("degradation_scenario", "clean")),
        )
        grouped[key].append(row)

    out: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        sender_device_id, network_profile, resolution, action_id, action_name, review_enabled, degradation_scenario = key
        rows = grouped[key]
        q = quality_by_key.get((action_id, action_name), {})
        first = rows[0]
        out.append(
            {
                "sender_device_id": sender_device_id,
                "network_profile": network_profile,
                "resolution": resolution,
                "action_id": action_id,
                "action_name": action_name,
                "strategy_id": first.get("strategy_id", action_id),
                "split": first.get("split", ""),
                "codec": first.get("codec", ""),
                "backend_review_enabled": review_enabled,
                "degradation_scenario": degradation_scenario,
                "n_rows": len(rows),
                "mean_latency_ms": _format_float(_mean([_finite_float(row["e2e_total_ms"]) for row in rows])),
                "mean_payload_bytes": _format_float(_mean([_finite_float(row["transmission_payload_bytes"]) for row in rows])),
                "mean_num_det": _format_float(_mean([_finite_float(row["candidate_num_det"]) for row in rows])),
                "quality_overall_f1": q.get("f1", ""),
                "quality_overall_recall": q.get("recall", ""),
                "quality_small_recall": q.get("recall_small", ""),
                "quality_small_ap50": q.get("ap50_small", ""),
                "quality_medium_recall": q.get("recall_medium", ""),
                "quality_large_recall": q.get("recall_large", ""),
            }
        )
    return out


def _norm_lower_better(value: float, values: Sequence[float]) -> float:
    vals = [v for v in values if math.isfinite(v)]
    if not math.isfinite(value) or not vals:
        return 0.0
    lo = min(vals)
    hi = max(vals)
    if hi <= lo:
        return 1.0
    return 1.0 - (value - lo) / (hi - lo)


def _build_winner_map(summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[
            (
                row["sender_device_id"],
                row["network_profile"],
                row["resolution"],
                row.get("degradation_scenario", "clean"),
            )
        ].append(row)

    preferences = {
        "latency-first": {"overall": 0.45, "small": 0.10, "latency": 0.30, "payload": 0.15},
        "small-object-first": {"overall": 0.20, "small": 0.55, "latency": 0.10, "payload": 0.15},
        "balanced-detection": {"overall": 0.35, "small": 0.25, "latency": 0.20, "payload": 0.20},
    }

    winners: List[Dict[str, Any]] = []
    for group_key, rows in sorted(grouped.items()):
        latencies = [_finite_float(row["mean_latency_ms"]) for row in rows]
        payloads = [_finite_float(row["mean_payload_bytes"]) for row in rows]
        for pref_name, weights in preferences.items():
            best: tuple[float, Dict[str, Any]] | None = None
            for row in rows:
                overall = max(_finite_float(row.get("quality_overall_f1")), _finite_float(row.get("quality_overall_recall")))
                small = _finite_float(row.get("quality_small_recall"))
                if not math.isfinite(overall):
                    overall = 0.0
                if not math.isfinite(small):
                    small = 0.0
                latency_score = _norm_lower_better(_finite_float(row["mean_latency_ms"]), latencies)
                payload_score = _norm_lower_better(_finite_float(row["mean_payload_bytes"]), payloads)
                score = (
                    weights["overall"] * overall
                    + weights["small"] * small
                    + weights["latency"] * latency_score
                    + weights["payload"] * payload_score
                )
                if best is None or score > best[0]:
                    best = (score, row)
            if best is None:
                continue
            score, row = best
            winners.append(
                {
                    "preference": pref_name,
                    "sender_device_id": group_key[0],
                    "network_profile": group_key[1],
                    "resolution": group_key[2],
                    "degradation_scenario": group_key[3],
                    "action_id": row["action_id"],
                    "action_name": row["action_name"],
                    "strategy_id": row["strategy_id"],
                    "split": row["split"],
                    "codec": row["codec"],
                    "backend_review_enabled": row["backend_review_enabled"],
                    "quality_overall_f1": row["quality_overall_f1"],
                    "quality_small_recall": row["quality_small_recall"],
                    "mean_latency_ms": row["mean_latency_ms"],
                    "mean_payload_bytes": row["mean_payload_bytes"],
                    "score": _format_float(score),
                }
            )
    return winners


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows = _run_candidates(args)
    candidate_csv = output_dir / "candidate_detail.csv"
    _write_csv(candidate_csv, candidate_rows, CANDIDATE_FIELDS)

    review_rows = _build_backend_review_rows(candidate_rows, args)
    review_csv = output_dir / "backend_review_detail.csv"
    _write_csv(review_csv, review_rows, REVIEW_FIELDS)

    scale_csv = output_dir / "scale_aware_gt.csv"
    ran_eval = _run_scale_eval_if_requested(args, review_csv, scale_csv)

    summary_rows = _build_summary(review_rows, scale_csv)
    summary_csv = output_dir / "cost_quality_summary.csv"
    _write_csv(summary_csv, summary_rows, SUMMARY_FIELDS)

    winner_rows = _build_winner_map(summary_rows)
    winner_csv = output_dir / "task_winner_map.csv"
    _write_csv(
        winner_csv,
        winner_rows,
        [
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
        ],
    )

    print("=" * 96)
    print(f"candidate_rows={len(candidate_rows)} | backend_review_rows={len(review_rows)} | scale_eval={ran_eval}")
    print(f"saved: {candidate_csv}")
    print(f"saved: {review_csv}")
    if ran_eval:
        print(f"saved: {scale_csv}")
    print(f"saved: {summary_csv}")
    print(f"saved: {winner_csv}")
    print("=" * 96)


if __name__ == "__main__":
    main()
