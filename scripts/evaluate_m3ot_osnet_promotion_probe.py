#!/usr/bin/env python3
"""Evaluate lightweight OSNet embeddings on M3OT promotion candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.osnet_reid import (  # noqa: E402
    build_osnet_x025,
    build_torchreid_osnet_x025,
    crop_to_tensor,
    embed_crops,
    latency_smoke,
    load_resized_rgb,
    parse_box,
)


@dataclass(frozen=True)
class FrameRange:
    name: str
    start: int
    end: int


def fmt_float(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def list_images(image_dir: Path) -> Dict[int, Path]:
    images: Dict[int, Path] = {}
    for child in sorted(image_dir.expanduser().iterdir()):
        if child.is_file() and child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            try:
                images[int(child.stem)] = child
            except ValueError:
                continue
    return images


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe OSNet embeddings for M3OT promote/reject candidate labels.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--osnet-checkpoint", type=Path)
    parser.add_argument("--backend", choices=["local", "torchreid"], default="local")
    parser.add_argument("--torchreid-path", type=Path, default=Path("/tmp/uav_osnet_deps"))
    parser.add_argument("--no-pretrained", action="store_true", help="For torchreid backend, disable ImageNet pretrained loading.")
    parser.add_argument("--frame-start", type=int, default=301)
    parser.add_argument("--frame-end", type=int, default=330)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--crop-w", type=int, default=128)
    parser.add_argument("--crop-h", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latency-smoke", action="store_true")
    parser.add_argument("--latency-batch-sizes", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--latency-runs", type=int, default=30)
    parser.add_argument("--latency-warmup", type=int, default=5)
    parser.add_argument("--blocks", type=int, nargs="+", default=[301, 330, 301, 400, 401, 500, 501, 600])
    parser.add_argument("--success-auc", type=float, default=0.71)
    parser.add_argument("--success-delta", type=float, default=0.06)
    parser.add_argument("--success-block-auc", type=float, default=0.65)
    parser.add_argument("--success-latency-p95-ms", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _read_rows(path: Path, *, frame_start: int, frame_end: int) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    required = {"frame_id", "label", "local_box", "support_box", "reid_similarity"}
    if rows:
        missing = sorted(required - set(rows[0].keys()))
        if missing:
            raise RuntimeError(f"{path} is missing required columns: {missing}")
    out = [row for row in rows if int(float(row["frame_id"])) >= int(frame_start) and int(float(row["frame_id"])) <= int(frame_end)]
    out.sort(key=lambda row: (int(float(row["frame_id"])), row.get("mode", ""), int(float(row.get("local_index", 0)))))
    return out


def _parse_blocks(values: Sequence[int]) -> List[FrameRange]:
    if len(values) % 2 != 0:
        raise ValueError("--blocks must contain START END pairs")
    blocks: List[FrameRange] = []
    for idx in range(0, len(values), 2):
        start = int(values[idx])
        end = int(values[idx + 1])
        if end < start:
            raise ValueError(f"Invalid block {start}-{end}")
        name = "smoke_301_330" if start == 301 and end == 330 else f"block_{start}_{end}"
        blocks.append(FrameRange(name=name, start=start, end=end))
    return blocks


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty((len(scores),), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    pos_ranks = ranks[labels > 0.5]
    return float((pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _frame_mask(frame_ids: np.ndarray, frame_range: FrameRange) -> np.ndarray:
    return (frame_ids >= frame_range.start) & (frame_ids <= frame_range.end)


def _collect_crops(
    rows: Sequence[Mapping[str, str]],
    *,
    source_a_images: Mapping[int, Path],
    source_b_images: Mapping[int, Path],
    img_w: int,
    img_h: int,
    crop_w: int,
    crop_h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    image_cache_a: Dict[int, np.ndarray] = {}
    image_cache_b: Dict[int, np.ndarray] = {}
    local_crops: List[torch.Tensor] = []
    support_crops: List[torch.Tensor] = []
    for row in rows:
        frame_id = int(float(row["frame_id"]))
        if frame_id not in image_cache_a:
            image_cache_a[frame_id] = load_resized_rgb(source_a_images[frame_id], img_w=int(img_w), img_h=int(img_h))
        if frame_id not in image_cache_b:
            image_cache_b[frame_id] = load_resized_rgb(source_b_images[frame_id], img_w=int(img_w), img_h=int(img_h))
        local_crops.append(crop_to_tensor(image_cache_a[frame_id], parse_box(row["local_box"]), crop_w=int(crop_w), crop_h=int(crop_h)))
        support_crops.append(crop_to_tensor(image_cache_b[frame_id], parse_box(row["support_box"]), crop_w=int(crop_w), crop_h=int(crop_h)))
    if not local_crops:
        shape = (0, 3, int(crop_h), int(crop_w))
        return torch.zeros(shape, dtype=torch.float32), torch.zeros(shape, dtype=torch.float32)
    return torch.stack(local_crops, dim=0), torch.stack(support_crops, dim=0)


def _metric_rows(
    *,
    rows: Sequence[Mapping[str, str]],
    blocks: Sequence[FrameRange],
    osnet_scores: np.ndarray,
    gem_scores: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
) -> List[Dict[str, object]]:
    metric_rows: List[Dict[str, object]] = []
    all_blocks = [FrameRange("selected_range", int(frame_ids.min()) if len(frame_ids) else 0, int(frame_ids.max()) if len(frame_ids) else 0), *blocks]
    for block in all_blocks:
        mask = _frame_mask(frame_ids, block)
        if not bool(mask.any()):
            continue
        os_auc = _auc(osnet_scores[mask], labels[mask])
        gem_auc = _auc(gem_scores[mask], labels[mask])
        metric_rows.append(
            {
                "split": block.name,
                "frame_start": block.start,
                "frame_end": block.end,
                "samples": int(mask.sum()),
                "positive": int(labels[mask].sum()),
                "positive_rate": fmt_float(float(labels[mask].mean()) if mask.any() else 0.0),
                "osnet_auc": fmt_float(os_auc),
                "gem_proj_auc": fmt_float(gem_auc),
                "delta_auc": fmt_float(os_auc - gem_auc if math.isfinite(os_auc) and math.isfinite(gem_auc) else float("nan")),
            }
        )
    return metric_rows


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_rows(args.candidate_csv, frame_start=int(args.frame_start), frame_end=int(args.frame_end))
    if not rows:
        raise RuntimeError("No candidate rows selected")
    source_a_images = list_images(args.source_a_image_dir)
    source_b_images = list_images(args.source_b_image_dir)
    missing_frames = sorted({int(float(row["frame_id"])) for row in rows if int(float(row["frame_id"])) not in source_a_images or int(float(row["frame_id"])) not in source_b_images})
    if missing_frames:
        raise RuntimeError(f"Missing source images for frames: {missing_frames[:8]}")

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    device = torch.device(args.device)
    pretrained_source = ""
    if args.backend == "torchreid":
        model, random_init, pretrained_source = build_torchreid_osnet_x025(
            checkpoint=args.osnet_checkpoint,
            device=device,
            torchreid_path=args.torchreid_path,
            pretrained=not bool(args.no_pretrained),
        )
    else:
        model, random_init = build_osnet_x025(
            checkpoint=args.osnet_checkpoint,
            embedding_dim=int(args.embedding_dim),
            device=device,
        )
        pretrained_source = "" if random_init else str(args.osnet_checkpoint)
    local_crops, support_crops = _collect_crops(
        rows,
        source_a_images=source_a_images,
        source_b_images=source_b_images,
        img_w=int(args.img_w),
        img_h=int(args.img_h),
        crop_w=int(args.crop_w),
        crop_h=int(args.crop_h),
    )
    local_emb = embed_crops(model, local_crops, device=device, batch_size=int(args.batch_size))
    support_emb = embed_crops(model, support_crops, device=device, batch_size=int(args.batch_size))
    osnet_scores = np.sum(local_emb * support_emb, axis=1).astype(np.float32)
    gem_scores = np.asarray([float(row["reid_similarity"]) for row in rows], dtype=np.float32)
    labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)
    frame_ids = np.asarray([int(float(row["frame_id"])) for row in rows], dtype=np.int32)
    blocks = _parse_blocks(args.blocks)

    score_rows = []
    for row, os_score in zip(rows, osnet_scores):
        score_rows.append(
            {
                "frame_id": int(float(row["frame_id"])),
                "mode": row.get("mode", ""),
                "label": int(float(row["label"])),
                "local_index": row.get("local_index", ""),
                "support_index": row.get("support_index", ""),
                "osnet_similarity": fmt_float(float(os_score)),
                "gem_proj_similarity": fmt_float(float(row["reid_similarity"])),
            }
        )
    write_csv(
        output_dir / "osnet_candidate_scores.csv",
        score_rows,
        ["frame_id", "mode", "label", "local_index", "support_index", "osnet_similarity", "gem_proj_similarity"],
    )

    metric_rows = _metric_rows(
        rows=rows,
        blocks=blocks,
        osnet_scores=osnet_scores,
        gem_scores=gem_scores,
        labels=labels,
        frame_ids=frame_ids,
    )
    write_csv(
        output_dir / "osnet_vs_gem_proj_auc_by_block.csv",
        metric_rows,
        ["split", "frame_start", "frame_end", "samples", "positive", "positive_rate", "osnet_auc", "gem_proj_auc", "delta_auc"],
    )

    latency_rows: List[Dict[str, object]] = []
    if bool(args.latency_smoke):
        crop_bank = torch.cat([local_crops, support_crops], dim=0)
        for item in latency_smoke(
            model,
            crop_bank,
            device=device,
            batch_sizes=args.latency_batch_sizes,
            warmup=int(args.latency_warmup),
            runs=int(args.latency_runs),
        ):
            latency_rows.append(
                {
                    "batch_size": item.batch_size,
                    "samples": item.samples,
                    "mean_ms_per_roi": fmt_float(item.mean_ms_per_roi),
                    "p50_ms_per_roi": fmt_float(item.p50_ms_per_roi),
                    "p95_ms_per_roi": fmt_float(item.p95_ms_per_roi),
                    "max_ms_per_roi": fmt_float(item.max_ms_per_roi),
                }
            )
    write_csv(
        output_dir / "jetson_osnet_latency_smoke.csv",
        latency_rows,
        ["batch_size", "samples", "mean_ms_per_roi", "p50_ms_per_roi", "p95_ms_per_roi", "max_ms_per_roi"],
    )

    selected = next((row for row in metric_rows if row["split"] == "selected_range"), metric_rows[0])
    os_auc = float(selected["osnet_auc"]) if selected["osnet_auc"] != "" else float("nan")
    gem_auc = float(selected["gem_proj_auc"]) if selected["gem_proj_auc"] != "" else float("nan")
    delta = os_auc - gem_auc if math.isfinite(os_auc) and math.isfinite(gem_auc) else float("nan")
    latency_p95_values = [float(row["p95_ms_per_roi"]) for row in latency_rows if row.get("p95_ms_per_roi", "") != ""]
    latency_pass = bool(latency_p95_values) and max(latency_p95_values) < float(args.success_latency_p95_ms)
    block_pass = True
    for row in metric_rows:
        if row["split"] == "block_501_600":
            continue
        if row["split"] == "selected_range":
            continue
        value = row.get("osnet_auc", "")
        if value != "" and float(value) < float(args.success_block_auc):
            block_pass = False
    success = {
        "random_init": bool(random_init),
        "selected_osnet_auc": fmt_float(os_auc),
        "selected_gem_proj_auc": fmt_float(gem_auc),
        "selected_delta_auc": fmt_float(delta),
        "auc_pass": bool((not random_init) and os_auc >= float(args.success_auc) and delta >= float(args.success_delta)),
        "block_pass": bool((not random_init) and block_pass),
        "latency_pass": bool(latency_pass),
        "experiment_pass": bool((not random_init) and os_auc >= float(args.success_auc) and delta >= float(args.success_delta) and block_pass and latency_pass),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "candidate_csv": str(args.candidate_csv),
                "source_a_image_dir": str(args.source_a_image_dir),
                "source_b_image_dir": str(args.source_b_image_dir),
                "osnet_checkpoint": "" if args.osnet_checkpoint is None else str(args.osnet_checkpoint),
                "backend": str(args.backend),
                "torchreid_path": str(args.torchreid_path),
                "pretrained_source": pretrained_source,
                "random_init": bool(random_init),
                "frame_range": [int(args.frame_start), int(args.frame_end)],
                "device": str(device),
                "crop_size": [int(args.crop_w), int(args.crop_h)],
                "success_criteria": {
                    "auc": float(args.success_auc),
                    "delta_auc": float(args.success_delta),
                    "block_auc": float(args.success_block_auc),
                    "latency_p95_ms": float(args.success_latency_p95_ms),
                },
                "seed": int(args.seed),
                "success": success,
                "note": "random_init=1 means AUC is a wiring diagnostic only; formal conclusions require --osnet-checkpoint.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(success, indent=2))


if __name__ == "__main__":
    main()
