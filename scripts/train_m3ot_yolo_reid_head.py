#!/usr/bin/env python3
"""Train lightweight ReID heads on frozen YOLO ROI features for M3OT."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from jetson_split_executor import YoloSplitExecutorJetson as YoloSplitExecutor
except ImportError:
    from jetson_split_executor import YoloSplitExecutor

from detection.yolo_reid import stable_hash_int  # noqa: E402


BoxXYWH = Tuple[float, float, float, float]
DEFAULT_VARIANTS = ("meanmax_l2", "gem_l2", "gem_proj", "attn_gem_proj")


@dataclass(frozen=True)
class MotBox:
    frame_id: int
    track_id: int
    box_xywh: BoxXYWH
    class_id: int
    visibility: float


@dataclass
class FeatureBank:
    rois: torch.Tensor
    frame_ids: np.ndarray
    track_ids: np.ndarray
    source_ids: np.ndarray
    source_names: Tuple[str, str]
    split_name: str

    @property
    def n_samples(self) -> int:
        return int(self.rois.shape[0])

    @property
    def channels(self) -> int:
        return int(self.rois.shape[1])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M3OT YOLO ROI ReID heads.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frame-start", type=int, default=1)
    parser.add_argument("--train-frame-end", type=int, default=300)
    parser.add_argument("--test-frame-start", type=int, default=301)
    parser.add_argument("--test-frame-end", type=int, default=600)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--roi-size", type=int, default=8)
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=512)
    parser.add_argument("--min-roi-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-identities", type=int, default=12)
    parser.add_argument("--instances-per-identity", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--triplet-margin", type=float, default=0.3)
    parser.add_argument("--triplet-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--part-k", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fmt(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_mot_gt(path: Path) -> Dict[int, Dict[int, MotBox]]:
    if not path.is_file():
        raise FileNotFoundError(f"GT not found: {path}")
    by_frame: Dict[int, Dict[int, MotBox]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_no}: expected at least 6 comma-separated fields")
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(value) for value in parts[2:6]]
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            if w <= 0 or h <= 0:
                continue
            by_frame[frame_id][track_id] = MotBox(
                frame_id=frame_id,
                track_id=track_id,
                box_xywh=(x, y, w, h),
                class_id=class_id,
                visibility=visibility,
            )
    return dict(by_frame)


def _list_images(image_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for child in sorted(image_dir.expanduser().iterdir()):
        if child.is_file() and child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            try:
                out[int(child.stem)] = child
            except ValueError:
                continue
    return out


def _preprocess_image(image_path: Path, *, device: torch.device, img_w: int, img_h: int) -> tuple[torch.Tensor, int, int]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    orig_h, orig_w = bgr.shape[:2]
    resized = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
    return tensor.unsqueeze(0).to(device, non_blocking=True), orig_w, orig_h


def _feature_roi(
    fmap: torch.Tensor,
    box_xywh: BoxXYWH,
    *,
    orig_w: int,
    orig_h: int,
    img_w: int,
    img_h: int,
    roi_size: int,
    min_roi_size: int,
) -> torch.Tensor | None:
    if fmap.ndim == 4:
        fmap = fmap[0]
    if fmap.ndim != 3:
        return None
    _, feat_h, feat_w = fmap.shape
    x, y, w, h = box_xywh
    sx = float(img_w) / max(float(orig_w), 1.0)
    sy = float(img_h) / max(float(orig_h), 1.0)
    x1 = x * sx
    y1 = y * sy
    x2 = (x + w) * sx
    y2 = (y + h) * sy
    fx1 = max(0, min(feat_w - 1, int(math.floor(x1 / max(float(img_w), 1.0) * feat_w))))
    fy1 = max(0, min(feat_h - 1, int(math.floor(y1 / max(float(img_h), 1.0) * feat_h))))
    fx2 = max(0, min(feat_w, int(math.ceil(x2 / max(float(img_w), 1.0) * feat_w))))
    fy2 = max(0, min(feat_h, int(math.ceil(y2 / max(float(img_h), 1.0) * feat_h))))
    if fx2 - fx1 < min_roi_size or fy2 - fy1 < min_roi_size:
        return None
    roi = fmap[:, fy1:fy2, fx1:fx2]
    if roi.numel() == 0:
        return None
    resized = F.interpolate(
        roi.unsqueeze(0).to(dtype=torch.float32),
        size=(int(roi_size), int(roi_size)),
        mode="bilinear",
        align_corners=False,
    )
    return resized[0].detach().cpu()


class FrozenYoloLayerExtractor:
    def __init__(self, *, weights: Path, device: str, layer: int) -> None:
        self.layer = int(layer)
        self.executor = YoloSplitExecutor(model_path=weights.expanduser().resolve(), device=torch.device(device))
        self.device = self.executor.device
        self.executor.net.eval()
        n_layers = len(self.executor.net.model)
        if self.layer < 0 or self.layer >= n_layers:
            raise ValueError(f"Invalid layer {self.layer}; model has {n_layers} layers")
        for param in self.executor.net.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def layer_output(self, image_path: Path, *, img_w: int, img_h: int) -> tuple[torch.Tensor, int, int]:
        tensor, orig_w, orig_h = _preprocess_image(image_path, device=self.device, img_w=img_w, img_h=img_h)
        outputs: Dict[int, Any] = {}
        x = tensor
        for idx, module in enumerate(self.executor.net.model):
            x_in = x if idx == 0 else self.executor._build_module_input(idx, outputs)
            outputs[idx] = module(x_in)
            if idx >= self.layer:
                break
        return outputs[self.layer], orig_w, orig_h


def _extract_source_frame(
    extractor: FrozenYoloLayerExtractor,
    *,
    image_path: Path,
    boxes_by_track: Mapping[int, MotBox],
    source_index: int,
    img_w: int,
    img_h: int,
    roi_size: int,
    min_roi_size: int,
) -> tuple[List[torch.Tensor], List[int], List[int], List[int]]:
    fmap, orig_w, orig_h = extractor.layer_output(image_path, img_w=img_w, img_h=img_h)
    rois: List[torch.Tensor] = []
    frame_ids: List[int] = []
    track_ids: List[int] = []
    source_ids: List[int] = []
    for track_id, mot_box in sorted(boxes_by_track.items()):
        roi = _feature_roi(
            fmap,
            mot_box.box_xywh,
            orig_w=orig_w,
            orig_h=orig_h,
            img_w=img_w,
            img_h=img_h,
            roi_size=roi_size,
            min_roi_size=min_roi_size,
        )
        if roi is None:
            continue
        rois.append(roi)
        frame_ids.append(int(mot_box.frame_id))
        track_ids.append(int(track_id))
        source_ids.append(int(source_index))
    return rois, frame_ids, track_ids, source_ids


def _bank_to_payload(bank: FeatureBank) -> Dict[str, object]:
    return {
        "rois": bank.rois,
        "frame_ids": bank.frame_ids,
        "track_ids": bank.track_ids,
        "source_ids": bank.source_ids,
        "source_names": bank.source_names,
        "split_name": bank.split_name,
    }


def _bank_from_payload(payload: Mapping[str, object]) -> FeatureBank:
    return FeatureBank(
        rois=payload["rois"],  # type: ignore[arg-type]
        frame_ids=np.asarray(payload["frame_ids"], dtype=np.int32),
        track_ids=np.asarray(payload["track_ids"], dtype=np.int32),
        source_ids=np.asarray(payload["source_ids"], dtype=np.int8),
        source_names=tuple(payload["source_names"]),  # type: ignore[arg-type]
        split_name=str(payload["split_name"]),
    )


def _build_or_load_bank(
    *,
    args: argparse.Namespace,
    split_name: str,
    frame_start: int,
    frame_end: int,
    cache_path: Path,
) -> FeatureBank:
    if cache_path.is_file() and not args.refresh_cache:
        payload = torch.load(cache_path, map_location="cpu")
        return _bank_from_payload(payload)

    gt_a = _load_mot_gt(args.source_a_gt)
    gt_b = _load_mot_gt(args.source_b_gt)
    images_a = _list_images(args.source_a_image_dir)
    images_b = _list_images(args.source_b_image_dir)
    extractor = FrozenYoloLayerExtractor(weights=args.weights, device=args.device, layer=args.layer)

    all_rois: List[torch.Tensor] = []
    frame_ids: List[int] = []
    track_ids: List[int] = []
    source_ids: List[int] = []

    for frame_id in range(int(frame_start), int(frame_end) + 1):
        if frame_id in images_a:
            rois, frames, tracks, sources = _extract_source_frame(
                extractor,
                image_path=images_a[frame_id],
                boxes_by_track=gt_a.get(frame_id, {}),
                source_index=0,
                img_w=args.img_w,
                img_h=args.img_h,
                roi_size=args.roi_size,
                min_roi_size=args.min_roi_size,
            )
            all_rois.extend(rois)
            frame_ids.extend(frames)
            track_ids.extend(tracks)
            source_ids.extend(sources)
        if frame_id in images_b:
            rois, frames, tracks, sources = _extract_source_frame(
                extractor,
                image_path=images_b[frame_id],
                boxes_by_track=gt_b.get(frame_id, {}),
                source_index=1,
                img_w=args.img_w,
                img_h=args.img_h,
                roi_size=args.roi_size,
                min_roi_size=args.min_roi_size,
            )
            all_rois.extend(rois)
            frame_ids.extend(frames)
            track_ids.extend(tracks)
            source_ids.extend(sources)
        if frame_id % 50 == 0:
            print(f"{split_name}: extracted_frame={frame_id}")

    if not all_rois:
        raise RuntimeError(f"No ROI features were extracted for {split_name}")
    bank = FeatureBank(
        rois=torch.stack(all_rois, dim=0).contiguous(),
        frame_ids=np.asarray(frame_ids, dtype=np.int32),
        track_ids=np.asarray(track_ids, dtype=np.int32),
        source_ids=np.asarray(source_ids, dtype=np.int8),
        source_names=(str(args.source_a_id), str(args.source_b_id)),
        split_name=split_name,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_bank_to_payload(bank), cache_path)
    return bank


def _inverse_softplus(value: float) -> float:
    return float(math.log(math.exp(value) - 1.0))


class GeMPool(nn.Module):
    def __init__(self, *, init_p: float = 3.0, min_p: float = 1.0, max_p: float = 8.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.min_p = float(min_p)
        self.max_p = float(max_p)
        self.eps = float(eps)
        self.raw_p = nn.Parameter(torch.tensor(_inverse_softplus(float(init_p) - self.min_p), dtype=torch.float32))

    def effective_p(self) -> torch.Tensor:
        p = self.min_p + F.softplus(self.raw_p)
        return torch.clamp(p, min=self.min_p, max=self.max_p)

    def forward(self, x: torch.Tensor, att: torch.Tensor | None = None) -> torch.Tensor:
        x_pos = torch.clamp(x, min=self.eps)
        p = self.effective_p()
        if att is None:
            pooled = x_pos.pow(p).mean(dim=(2, 3))
        else:
            pooled = (x_pos.pow(p) * att).sum(dim=(2, 3))
        return torch.clamp(pooled, min=self.eps).pow(1.0 / p)


class MeanMaxL2Head(nn.Module):
    trainable = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        mean = x.mean(dim=(2, 3))
        max_values = x.amax(dim=(2, 3))
        emb = F.normalize(torch.cat([mean, max_values], dim=1), dim=1)
        return emb, None


class GemL2Head(nn.Module):
    trainable = True

    def __init__(self) -> None:
        super().__init__()
        self.pool = GeMPool()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        emb = F.normalize(self.pool(x), dim=1)
        return emb, None


class ProjectedReIDHead(nn.Module):
    trainable = True

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        embed_dim: int,
        hidden_dim: int,
        use_attention: bool,
        part_k: int | None = None,
    ) -> None:
        super().__init__()
        self.use_attention = bool(use_attention)
        self.part_k = int(part_k) if part_k else None
        self.pool = GeMPool()
        self.attn = nn.Conv2d(in_channels, 1, kernel_size=1) if self.use_attention else None
        pool_dim = in_channels * (self.part_k if self.part_k else 1)
        self.projector = nn.Sequential(
            nn.Linear(pool_dim, int(hidden_dim), bias=False),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), int(embed_dim), bias=False),
            nn.BatchNorm1d(int(embed_dim)),
        )
        self.classifier = nn.Linear(int(embed_dim), int(num_classes))

    def _attention(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.attn is None:
            return None
        logits = self.attn(x)
        b, _, h, w = logits.shape
        return F.softmax(logits.view(b, 1, h * w), dim=2).view(b, 1, h, w)

    def _pool_one(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x, self._attention(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.part_k:
            parts = torch.chunk(x, chunks=self.part_k, dim=2)
            pooled = torch.cat([self._pool_one(part) for part in parts], dim=1)
        else:
            pooled = self._pool_one(x)
        projected = self.projector(pooled)
        emb = F.normalize(projected, dim=1)
        logits = self.classifier(projected)
        return emb, logits


def _build_model(variant: str, *, in_channels: int, num_classes: int, args: argparse.Namespace) -> nn.Module:
    if variant == "meanmax_l2":
        return MeanMaxL2Head()
    if variant == "gem_l2":
        return GemL2Head()
    if variant == "gem_proj":
        return ProjectedReIDHead(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            use_attention=False,
        )
    if variant == "attn_gem_proj":
        return ProjectedReIDHead(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            use_attention=True,
        )
    if variant == "part_attn_gem_proj":
        return ProjectedReIDHead(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            use_attention=True,
            part_k=args.part_k,
        )
    raise ValueError(f"Unknown variant: {variant}")


def _labels_to_class_ids(track_ids: np.ndarray) -> tuple[Dict[int, int], torch.Tensor]:
    unique = sorted(int(value) for value in np.unique(track_ids))
    mapping = {track_id: idx for idx, track_id in enumerate(unique)}
    class_ids = torch.tensor([mapping[int(value)] for value in track_ids], dtype=torch.long)
    return mapping, class_ids


def _iter_reid_batches(
    labels: torch.Tensor,
    *,
    batch_identities: int,
    instances_per_identity: int,
    steps: int,
    rng: random.Random,
) -> Iterable[List[int]]:
    by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, label in enumerate(labels.tolist()):
        by_label[int(label)].append(int(idx))
    eligible = [label for label, indices in by_label.items() if len(indices) >= 2]
    if len(eligible) < 2:
        raise RuntimeError("Need at least two identities with two samples each for triplet training")
    for _ in range(int(steps)):
        if len(eligible) >= batch_identities:
            chosen_labels = rng.sample(eligible, int(batch_identities))
        else:
            chosen_labels = [rng.choice(eligible) for _ in range(int(batch_identities))]
        batch: List[int] = []
        for label in chosen_labels:
            indices = by_label[label]
            if len(indices) >= instances_per_identity:
                batch.extend(rng.sample(indices, int(instances_per_identity)))
            else:
                batch.extend(rng.choices(indices, k=int(instances_per_identity)))
        rng.shuffle(batch)
        yield batch


def _batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, *, margin: float) -> torch.Tensor:
    distances = torch.cdist(embeddings, embeddings, p=2)
    same = labels[:, None].eq(labels[None, :])
    eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
    positive_mask = same & ~eye
    negative_mask = ~same

    valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not bool(valid.any()):
        return embeddings.sum() * 0.0

    pos_dist = distances.masked_fill(~positive_mask, -1.0)
    hardest_pos = pos_dist.max(dim=1).values
    neg_dist = distances.masked_fill(~negative_mask, float("inf"))
    hardest_neg = neg_dist.min(dim=1).values
    losses = F.relu(hardest_pos - hardest_neg + float(margin))
    return losses[valid].mean()


def _gem_p_value(model: nn.Module) -> float | None:
    for module in model.modules():
        if isinstance(module, GeMPool):
            return float(module.effective_p().detach().cpu())
    return None


def _train_model(
    *,
    variant: str,
    model: nn.Module,
    train_bank: FeatureBank,
    train_labels: torch.Tensor,
    args: argparse.Namespace,
    output_dir: Path,
) -> List[Dict[str, object]]:
    if not getattr(model, "trainable", True):
        return []
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    batch_size = int(args.batch_identities) * int(args.instances_per_identity)
    steps = max(1, int(math.ceil(train_bank.n_samples / max(batch_size, 1))))
    rng = random.Random(int(args.seed) + stable_hash_int(variant) % 100_000)
    history: List[Dict[str, object]] = []

    x_cpu = train_bank.rois
    y_cpu = train_labels
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        loss_sum = 0.0
        triplet_sum = 0.0
        ce_sum = 0.0
        n_steps = 0
        for indices in _iter_reid_batches(
            y_cpu,
            batch_identities=int(args.batch_identities),
            instances_per_identity=int(args.instances_per_identity),
            steps=steps,
            rng=rng,
        ):
            idx = torch.tensor(indices, dtype=torch.long)
            x = x_cpu[idx].to(device, non_blocking=True)
            labels = y_cpu[idx].to(device, non_blocking=True)
            embeddings, logits = model(x)
            triplet_loss = _batch_hard_triplet_loss(
                embeddings,
                labels,
                margin=float(args.triplet_margin),
            )
            ce_loss = torch.zeros((), device=device)
            if logits is not None and float(args.ce_weight) > 0.0:
                ce_loss = F.cross_entropy(logits, labels)
            loss = float(args.triplet_weight) * triplet_loss + float(args.ce_weight) * ce_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach().cpu())
            triplet_sum += float(triplet_loss.detach().cpu())
            ce_sum += float(ce_loss.detach().cpu())
            n_steps += 1

        row = {
            "variant": variant,
            "epoch": epoch,
            "loss": _fmt(loss_sum / max(n_steps, 1)),
            "triplet_loss": _fmt(triplet_sum / max(n_steps, 1)),
            "ce_loss": _fmt(ce_sum / max(n_steps, 1)),
            "gem_p": _fmt(_gem_p_value(model) or float("nan")),
        }
        history.append(row)
        print(
            f"{variant}: epoch={epoch} loss={row['loss']} "
            f"triplet={row['triplet_loss']} ce={row['ce_loss']} p={row['gem_p']}"
        )

    torch.save(
        {
            "variant": variant,
            "state_dict": model.state_dict(),
            "args": vars(args),
        },
        output_dir / f"{variant}_head.pt",
    )
    return history


@torch.no_grad()
def _embed_bank(model: nn.Module, bank: FeatureBank, *, device: torch.device, batch_size: int) -> np.ndarray:
    model.to(device)
    model.eval()
    embeddings: List[np.ndarray] = []
    for start in range(0, bank.n_samples, int(batch_size)):
        batch = bank.rois[start : start + int(batch_size)].to(device, non_blocking=True)
        emb, _ = model(batch)
        embeddings.append(emb.detach().cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def _auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return float("nan")
    labeled = [(float(score), 1) for score in pos_scores] + [(float(score), 0) for score in neg_scores]
    labeled.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    rank = 1
    idx = 0
    while idx < len(labeled):
        end = idx + 1
        while end < len(labeled) and labeled[end][0] == labeled[idx][0]:
            end += 1
        avg_rank = (rank + rank + (end - idx) - 1) / 2.0
        rank_sum_pos += avg_rank * sum(label for _, label in labeled[idx:end])
        rank += end - idx
        idx = end
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_precision(sorted_is_positive: np.ndarray) -> float:
    n_pos = int(sorted_is_positive.sum())
    if n_pos <= 0:
        return float("nan")
    cum_pos = np.cumsum(sorted_is_positive)
    ranks = np.arange(1, sorted_is_positive.size + 1)
    precision_at_k = cum_pos / ranks
    return float((precision_at_k * sorted_is_positive).sum() / n_pos)


def _evaluate_embeddings(
    *,
    variant: str,
    embeddings: np.ndarray,
    bank: FeatureBank,
) -> tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    by_frame_source: Dict[tuple[int, int], List[int]] = defaultdict(list)
    for idx, (frame_id, source_id) in enumerate(zip(bank.frame_ids.tolist(), bank.source_ids.tolist())):
        by_frame_source[(int(frame_id), int(source_id))].append(int(idx))

    rank_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    candidate_counts: List[int] = []
    ap_values: List[float] = []
    reciprocal: List[float] = []
    top_hits = {1: 0, 3: 0, 5: 0}

    for (frame_id, source_id), anchor_indices in sorted(by_frame_source.items()):
        if source_id != 0:
            continue
        candidate_indices = by_frame_source.get((frame_id, 1), [])
        if len(candidate_indices) < 2:
            continue
        candidate_tracks = bank.track_ids[candidate_indices]
        candidate_emb = embeddings[candidate_indices]
        for anchor_idx in anchor_indices:
            anchor_track = int(bank.track_ids[anchor_idx])
            is_positive = candidate_tracks == anchor_track
            if not bool(is_positive.any()):
                continue
            scores = candidate_emb @ embeddings[anchor_idx]
            order = np.argsort(-scores)
            sorted_positive = is_positive[order].astype(np.float32)
            positive_positions = np.flatnonzero(sorted_positive > 0)
            if positive_positions.size == 0:
                continue
            rank = int(positive_positions[0] + 1)
            ap = _average_precision(sorted_positive)
            candidate_counts.append(int(len(candidate_indices)))
            ap_values.append(float(ap))
            reciprocal.append(1.0 / float(rank))
            for k in top_hits:
                if rank <= k:
                    top_hits[k] += 1
            positive_score = float(scores[order[positive_positions[0]]])
            rank_rows.append(
                {
                    "variant": variant,
                    "frame_id": int(frame_id),
                    "anchor_track_id": anchor_track,
                    "positive_rank": rank,
                    "candidate_count": int(len(candidate_indices)),
                    "positive_score": _fmt(positive_score),
                    "ap": _fmt(ap),
                    "reciprocal_rank": _fmt(1.0 / float(rank)),
                }
            )
            for candidate_idx, score, label in zip(candidate_indices, scores.tolist(), is_positive.tolist()):
                row = {
                    "variant": variant,
                    "frame_id": int(frame_id),
                    "anchor_track_id": anchor_track,
                    "candidate_track_id": int(bank.track_ids[candidate_idx]),
                    "label": int(bool(label)),
                    "score": _fmt(float(score)),
                }
                pair_rows.append(row)
                if label:
                    pos_scores.append(float(score))
                else:
                    neg_scores.append(float(score))

    n_queries = len(rank_rows)
    summary = {
        "variant": variant,
        "n_query": n_queries,
        "n_pair": len(pair_rows),
        "n_positive_pair": len(pos_scores),
        "n_negative_pair": len(neg_scores),
        "mean_candidate_count": _fmt(float(np.mean(candidate_counts)) if candidate_counts else float("nan")),
        "auc": _fmt(_auc(pos_scores, neg_scores)),
        "rank1": _fmt(top_hits[1] / n_queries if n_queries else float("nan")),
        "rank3": _fmt(top_hits[3] / n_queries if n_queries else float("nan")),
        "rank5": _fmt(top_hits[5] / n_queries if n_queries else float("nan")),
        "mrr": _fmt(float(np.mean(reciprocal)) if reciprocal else float("nan")),
        "map": _fmt(float(np.mean(ap_values)) if ap_values else float("nan")),
    }
    return summary, rank_rows, pair_rows


def main() -> None:
    args = _parse_args()
    _set_seed(int(args.seed))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cache = output_dir / f"cache_train_l{args.layer}_r{args.roi_size}_{args.train_frame_start}_{args.train_frame_end}.pt"
    test_cache = output_dir / f"cache_test_l{args.layer}_r{args.roi_size}_{args.test_frame_start}_{args.test_frame_end}.pt"
    train_bank = _build_or_load_bank(
        args=args,
        split_name="train",
        frame_start=int(args.train_frame_start),
        frame_end=int(args.train_frame_end),
        cache_path=train_cache,
    )
    test_bank = _build_or_load_bank(
        args=args,
        split_name="test",
        frame_start=int(args.test_frame_start),
        frame_end=int(args.test_frame_end),
        cache_path=test_cache,
    )

    label_map, train_labels = _labels_to_class_ids(train_bank.track_ids)
    summary_rows: List[Dict[str, object]] = []
    history_rows: List[Dict[str, object]] = []
    all_rank_rows: List[Dict[str, object]] = []
    all_pair_rows: List[Dict[str, object]] = []
    device = torch.device(args.device)

    metadata_rows = [
        {"key": "source_a_id", "value": args.source_a_id},
        {"key": "source_b_id", "value": args.source_b_id},
        {"key": "weights", "value": str(args.weights)},
        {"key": "layer", "value": int(args.layer)},
        {"key": "roi_size", "value": int(args.roi_size)},
        {"key": "train_frames", "value": f"{args.train_frame_start}-{args.train_frame_end}"},
        {"key": "test_frames", "value": f"{args.test_frame_start}-{args.test_frame_end}"},
        {"key": "train_samples", "value": train_bank.n_samples},
        {"key": "test_samples", "value": test_bank.n_samples},
        {"key": "train_identities", "value": len(label_map)},
        {"key": "device", "value": args.device},
    ]
    _write_csv(output_dir / "run_metadata.csv", metadata_rows, ["key", "value"])

    for variant in args.variants:
        print("=" * 96)
        print(f"variant={variant}")
        model = _build_model(variant, in_channels=train_bank.channels, num_classes=len(label_map), args=args)
        variant_history = _train_model(
            variant=variant,
            model=model,
            train_bank=train_bank,
            train_labels=train_labels,
            args=args,
            output_dir=output_dir,
        )
        history_rows.extend(variant_history)
        embeddings = _embed_bank(model, test_bank, device=device, batch_size=int(args.eval_batch_size))
        summary, rank_rows, pair_rows = _evaluate_embeddings(variant=variant, embeddings=embeddings, bank=test_bank)
        p_value = _gem_p_value(model)
        summary.update(
            {
                "trained": bool(getattr(model, "trainable", True)),
                "epochs": int(args.epochs) if getattr(model, "trainable", True) else 0,
                "gem_p": _fmt(p_value if p_value is not None else float("nan")),
            }
        )
        summary_rows.append(summary)
        all_rank_rows.extend(rank_rows)
        all_pair_rows.extend(pair_rows)
        print(
            f"{variant}: rank1={summary['rank1']} rank3={summary['rank3']} "
            f"rank5={summary['rank5']} mAP={summary['map']} mrr={summary['mrr']} auc={summary['auc']}"
        )

    summary_fields = [
        "variant",
        "trained",
        "epochs",
        "gem_p",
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
    ]
    history_fields = ["variant", "epoch", "loss", "triplet_loss", "ce_loss", "gem_p"]
    rank_fields = [
        "variant",
        "frame_id",
        "anchor_track_id",
        "positive_rank",
        "candidate_count",
        "positive_score",
        "ap",
        "reciprocal_rank",
    ]
    pair_fields = ["variant", "frame_id", "anchor_track_id", "candidate_track_id", "label", "score"]

    _write_csv(output_dir / "reid_variant_summary.csv", summary_rows, summary_fields)
    _write_csv(output_dir / "reid_training_history.csv", history_rows, history_fields)
    _write_csv(output_dir / "reid_rank_detail.csv", all_rank_rows, rank_fields)
    _write_csv(output_dir / "reid_pair_scores_sample.csv", all_pair_rows[:5000], pair_fields)
    _write_csv(output_dir / "reid_pair_scores.csv", all_pair_rows, pair_fields)

    print("=" * 96)
    print(f"saved: {output_dir / 'reid_variant_summary.csv'}")
    for row in summary_rows:
        print(
            f"{row['variant']}: rank1={row['rank1']} rank3={row['rank3']} "
            f"rank5={row['rank5']} mAP={row['map']} mrr={row['mrr']} auc={row['auc']} p={row['gem_p']}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
