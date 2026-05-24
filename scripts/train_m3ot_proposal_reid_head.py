#!/usr/bin/env python3
"""Train lightweight ReID heads on M3OT detector proposal ROI features."""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evaluate_m3ot_reid_proposal_association as proposal_eval  # noqa: E402
from detection.yolo_reid import (  # noqa: E402
    MeanMaxL2Head,
    batch_hard_triplet_loss,
    build_head_from_checkpoint,
    build_reid_head,
    embed_tensor,
    fmt_float,
    gem_p_value,
    set_seed,
    stable_hash_int,
    write_csv,
)


DEFAULT_VARIANTS = ("proposal_matched_gem_proj", "proposal_bgneg_gem_proj")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train proposal-level M3OT ReID heads.")
    parser.add_argument("--source-a-id", required=True)
    parser.add_argument("--source-a-image-dir", type=Path, required=True)
    parser.add_argument("--source-a-gt", type=Path, required=True)
    parser.add_argument("--source-b-id", required=True)
    parser.add_argument("--source-b-image-dir", type=Path, required=True)
    parser.add_argument("--source-b-gt", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-head-checkpoint", type=Path, default=None)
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
    parser.add_argument("--train-action-ids", nargs="+", default=["B1"])
    parser.add_argument("--eval-action-ids", nargs="+", default=["B0", "B1"])
    parser.add_argument("--bbox-conf-thres", type=float, default=0.25)
    parser.add_argument("--proposal-conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--proposal-max-det", type=int, default=1000)
    parser.add_argument("--gt-match-iou-thres", type=float, default=0.50)
    parser.add_argument("--target-class-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-identities", type=int, default=12)
    parser.add_argument("--instances-per-identity", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--triplet-margin", type=float, default=0.3)
    parser.add_argument("--triplet-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--bg-neg-weight", type=float, default=0.5)
    parser.add_argument("--bg-sim-margin", type=float, default=0.45)
    parser.add_argument("--bg-per-matched", type=float, default=1.0)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--part-k", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--pair-score-sample-limit", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def _action_suffix(action_ids: Sequence[str]) -> str:
    return "-".join(str(value) for value in action_ids)


def _sample_args(args: argparse.Namespace, *, frame_start: int, frame_end: int, action_ids: Sequence[str]) -> argparse.Namespace:
    out = copy.copy(args)
    out.frame_start = int(frame_start)
    out.frame_end = int(frame_end)
    out.eval_action_ids = list(action_ids)
    return out


def _load_split_samples(
    args: argparse.Namespace,
    *,
    split_name: str,
    frame_start: int,
    frame_end: int,
    action_ids: Sequence[str],
    output_dir: Path,
) -> tuple[List[proposal_eval.ProposalSample], List[Mapping[str, object]]]:
    sample_args = _sample_args(args, frame_start=frame_start, frame_end=frame_end, action_ids=action_ids)
    cache_name = (
        f"proposal_cache_{split_name}_{_action_suffix(action_ids)}_"
        f"l{args.layer}_r{args.roi_size}_{frame_start}_{frame_end}.pt"
    )
    return proposal_eval._build_or_load_samples(sample_args, output_dir / cache_name)


def _label_map(samples: Sequence[proposal_eval.ProposalSample]) -> tuple[Dict[int, int], torch.Tensor]:
    track_ids = sorted({int(sample.matched_track_id) for sample in samples if sample.matched_track_id >= 0})
    mapping = {track_id: idx for idx, track_id in enumerate(track_ids)}
    labels = torch.tensor([mapping[int(sample.matched_track_id)] for sample in samples], dtype=torch.long)
    return mapping, labels


def _eligible_matched_samples(
    samples: Sequence[proposal_eval.ProposalSample],
    *,
    action_ids: Sequence[str],
) -> List[proposal_eval.ProposalSample]:
    allowed = {str(value) for value in action_ids}
    return [sample for sample in samples if sample.action_id in allowed and sample.matched_track_id >= 0]


def _background_samples(
    samples: Sequence[proposal_eval.ProposalSample],
    *,
    action_ids: Sequence[str],
) -> List[proposal_eval.ProposalSample]:
    allowed = {str(value) for value in action_ids}
    return [sample for sample in samples if sample.action_id in allowed and sample.matched_track_id < 0]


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
        raise RuntimeError("Need at least two identities with two matched proposal samples each")
    for _ in range(int(steps)):
        if len(eligible) >= int(batch_identities):
            chosen_labels = rng.sample(eligible, int(batch_identities))
        else:
            chosen_labels = [rng.choice(eligible) for _ in range(int(batch_identities))]
        batch: List[int] = []
        for label in chosen_labels:
            indices = by_label[int(label)]
            if len(indices) >= int(instances_per_identity):
                batch.extend(rng.sample(indices, int(instances_per_identity)))
            else:
                batch.extend(rng.choices(indices, k=int(instances_per_identity)))
        rng.shuffle(batch)
        yield batch


def _variant_uses_background(variant: str) -> bool:
    return str(variant) == "proposal_bgneg_gem_proj"


def _build_model(*, in_channels: int, num_classes: int, args: argparse.Namespace) -> torch.nn.Module:
    return build_reid_head(
        "gem_proj",
        in_channels=int(in_channels),
        num_classes=int(num_classes),
        embed_dim=int(args.embed_dim),
        hidden_dim=int(args.hidden_dim),
        part_k=int(args.part_k),
    )


def _bg_negative_loss(
    *,
    matched_embeddings: torch.Tensor,
    bg_embeddings: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if bg_embeddings.numel() == 0:
        return matched_embeddings.sum() * 0.0
    sims = bg_embeddings @ matched_embeddings.T
    max_sim = sims.max(dim=1).values
    return F.relu(max_sim - float(margin)).mean()


def _train_variant(
    *,
    variant: str,
    model: torch.nn.Module,
    matched_rois: torch.Tensor,
    labels: torch.Tensor,
    bg_rois: torch.Tensor | None,
    args: argparse.Namespace,
    output_dir: Path,
) -> List[Mapping[str, object]]:
    device = torch.device(args.device)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    batch_size = int(args.batch_identities) * int(args.instances_per_identity)
    steps = max(1, int(math.ceil(int(matched_rois.shape[0]) / max(batch_size, 1))))
    rng = random.Random(int(args.seed) + stable_hash_int(variant) % 100_000)
    history: List[Mapping[str, object]] = []
    use_bg = _variant_uses_background(variant) and bg_rois is not None and int(bg_rois.shape[0]) > 0

    for epoch in range(1, int(args.epochs) + 1):
        loss_sum = 0.0
        triplet_sum = 0.0
        ce_sum = 0.0
        bg_sum = 0.0
        n_steps = 0
        for indices in _iter_reid_batches(
            labels,
            batch_identities=int(args.batch_identities),
            instances_per_identity=int(args.instances_per_identity),
            steps=steps,
            rng=rng,
        ):
            idx = torch.tensor(indices, dtype=torch.long)
            x = matched_rois[idx].to(device, non_blocking=True)
            y = labels[idx].to(device, non_blocking=True)
            embeddings, logits = model(x)
            triplet_loss = batch_hard_triplet_loss(embeddings, y, margin=float(args.triplet_margin))
            ce_loss = torch.zeros((), device=device)
            if logits is not None and float(args.ce_weight) > 0.0:
                ce_loss = F.cross_entropy(logits, y)

            bg_loss = torch.zeros((), device=device)
            if use_bg:
                bg_count = max(1, int(round(float(args.bg_per_matched) * len(indices))))
                bg_indices = torch.tensor(
                    rng.choices(range(int(bg_rois.shape[0])), k=bg_count),
                    dtype=torch.long,
                )
                bg_batch = bg_rois[bg_indices].to(device, non_blocking=True)
                bg_embeddings, _ = model(bg_batch)
                bg_loss = _bg_negative_loss(
                    matched_embeddings=embeddings,
                    bg_embeddings=bg_embeddings,
                    margin=float(args.bg_sim_margin),
                )

            loss = (
                float(args.triplet_weight) * triplet_loss
                + float(args.ce_weight) * ce_loss
                + (float(args.bg_neg_weight) * bg_loss if use_bg else 0.0)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach().cpu())
            triplet_sum += float(triplet_loss.detach().cpu())
            ce_sum += float(ce_loss.detach().cpu())
            bg_sum += float(bg_loss.detach().cpu())
            n_steps += 1

        row = {
            "variant": variant,
            "epoch": epoch,
            "loss": fmt_float(loss_sum / max(n_steps, 1)),
            "triplet_loss": fmt_float(triplet_sum / max(n_steps, 1)),
            "ce_loss": fmt_float(ce_sum / max(n_steps, 1)),
            "bg_neg_loss": fmt_float(bg_sum / max(n_steps, 1)),
            "gem_p": fmt_float(gem_p_value(model) or float("nan")),
        }
        history.append(row)
        print(
            f"{variant}: epoch={epoch} loss={row['loss']} triplet={row['triplet_loss']} "
            f"ce={row['ce_loss']} bg={row['bg_neg_loss']} p={row['gem_p']}"
        )

    checkpoint_dir = output_dir / "trained_head_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant": "gem_proj",
            "training_variant": variant,
            "state_dict": model.state_dict(),
            "args": vars(args),
        },
        checkpoint_dir / f"{variant}_head.pt",
    )
    return history


def _embed_and_evaluate(
    *,
    models: Mapping[str, torch.nn.Module],
    samples: Sequence[proposal_eval.ProposalSample],
    args: argparse.Namespace,
) -> tuple[List[Mapping[str, object]], List[Mapping[str, object]], List[Mapping[str, object]]]:
    rois = torch.stack([sample.roi for sample in samples], dim=0).contiguous()
    device = torch.device(args.device)
    summary_rows: List[Mapping[str, object]] = []
    rank_rows: List[Mapping[str, object]] = []
    pair_rows: List[Mapping[str, object]] = []
    for variant, model in models.items():
        embeddings = embed_tensor(model, rois, device=device, batch_size=int(args.eval_batch_size))
        for action_id in args.eval_action_ids:
            summary, ranks, pairs = proposal_eval._evaluate_action_variant(
                action_id=str(action_id),
                variant=str(variant),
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


def _training_sample_summary(
    *,
    samples: Sequence[proposal_eval.ProposalSample],
    split_name: str,
) -> List[Mapping[str, object]]:
    grouped: Dict[tuple[str, str], List[proposal_eval.ProposalSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.action_id, sample.source_id)].append(sample)
    rows: List[Mapping[str, object]] = []
    for (action_id, source_id), items in sorted(grouped.items()):
        matched = [sample for sample in items if sample.matched_track_id >= 0]
        unmatched = [sample for sample in items if sample.matched_track_id < 0]
        rows.append(
            {
                "split": split_name,
                "action_id": action_id,
                "source_id": source_id,
                "n_samples": len(items),
                "n_matched": len(matched),
                "n_unmatched": len(unmatched),
                "match_rate": fmt_float(len(matched) / len(items) if items else float("nan")),
                "n_unique_tracks": len({sample.matched_track_id for sample in matched}),
                "mean_score": fmt_float(float(np.mean([sample.score for sample in items])) if items else float("nan")),
                "mean_matched_iou": fmt_float(
                    float(np.mean([sample.matched_iou for sample in matched])) if matched else float("nan")
                ),
            }
        )
    return rows


def _check_training_data(matched_samples: Sequence[proposal_eval.ProposalSample]) -> None:
    counts = Counter(int(sample.matched_track_id) for sample in matched_samples)
    eligible = [track_id for track_id, count in counts.items() if count >= 2]
    if len(eligible) < 2:
        raise RuntimeError(
            f"Need at least two identities with >=2 matched proposals; found {len(eligible)} eligible identities"
        )


def main() -> None:
    args = _parse_args()
    set_seed(int(args.seed))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples, train_match_rows = _load_split_samples(
        args,
        split_name="train",
        frame_start=int(args.train_frame_start),
        frame_end=int(args.train_frame_end),
        action_ids=list(args.train_action_ids),
        output_dir=output_dir,
    )
    test_samples, test_match_rows = _load_split_samples(
        args,
        split_name="test",
        frame_start=int(args.test_frame_start),
        frame_end=int(args.test_frame_end),
        action_ids=list(args.eval_action_ids),
        output_dir=output_dir,
    )
    matched_samples = _eligible_matched_samples(train_samples, action_ids=list(args.train_action_ids))
    bg_samples = _background_samples(train_samples, action_ids=list(args.train_action_ids))
    _check_training_data(matched_samples)

    matched_rois = torch.stack([sample.roi for sample in matched_samples], dim=0).contiguous()
    bg_rois = torch.stack([sample.roi for sample in bg_samples], dim=0).contiguous() if bg_samples else None
    label_map, labels = _label_map(matched_samples)

    models: Dict[str, torch.nn.Module] = {"meanmax_l2": MeanMaxL2Head()}
    if args.baseline_head_checkpoint is not None:
        models["gt_roi_gem_proj_baseline"] = build_head_from_checkpoint(
            args.baseline_head_checkpoint,
            in_channels=int(matched_rois.shape[1]),
            variant="gem_proj",
            map_location="cpu",
        )

    history_rows: List[Mapping[str, object]] = []
    for variant in args.variants:
        if str(variant) not in DEFAULT_VARIANTS:
            raise ValueError(f"Unknown proposal training variant: {variant}")
        print("=" * 96)
        print(f"variant={variant}")
        model = _build_model(in_channels=int(matched_rois.shape[1]), num_classes=len(label_map), args=args)
        history_rows.extend(
            _train_variant(
                variant=str(variant),
                model=model,
                matched_rois=matched_rois,
                labels=labels,
                bg_rois=bg_rois,
                args=args,
                output_dir=output_dir,
            )
        )
        models[str(variant)] = model

    summary_rows, rank_rows, pair_rows = _embed_and_evaluate(models=models, samples=test_samples, args=args)
    sample_summary_rows = _training_sample_summary(samples=train_samples, split_name="train")
    sample_summary_rows.extend(_training_sample_summary(samples=test_samples, split_name="test"))

    metadata_rows = [
        {"key": "source_a_id", "value": args.source_a_id},
        {"key": "source_b_id", "value": args.source_b_id},
        {"key": "weights", "value": str(args.weights)},
        {"key": "baseline_head_checkpoint", "value": "" if args.baseline_head_checkpoint is None else str(args.baseline_head_checkpoint)},
        {"key": "train_frames", "value": f"{args.train_frame_start}-{args.train_frame_end}"},
        {"key": "test_frames", "value": f"{args.test_frame_start}-{args.test_frame_end}"},
        {"key": "train_action_ids", "value": " ".join(args.train_action_ids)},
        {"key": "eval_action_ids", "value": " ".join(args.eval_action_ids)},
        {"key": "layer", "value": int(args.layer)},
        {"key": "roi_size", "value": int(args.roi_size)},
        {"key": "bbox_conf_thres", "value": float(args.bbox_conf_thres)},
        {"key": "proposal_conf_thres", "value": float(args.proposal_conf_thres)},
        {"key": "gt_match_iou_thres", "value": float(args.gt_match_iou_thres)},
        {"key": "train_matched_samples", "value": len(matched_samples)},
        {"key": "train_background_samples", "value": len(bg_samples)},
        {"key": "train_identities", "value": len(label_map)},
        {"key": "device", "value": str(args.device)},
        {"key": "seed", "value": int(args.seed)},
    ]

    write_csv(output_dir / "run_metadata.csv", metadata_rows, ["key", "value"])
    write_csv(
        output_dir / "proposal_reid_training_sample_summary.csv",
        sample_summary_rows,
        [
            "split",
            "action_id",
            "source_id",
            "n_samples",
            "n_matched",
            "n_unmatched",
            "match_rate",
            "n_unique_tracks",
            "mean_score",
            "mean_matched_iou",
        ],
    )
    write_csv(
        output_dir / "proposal_reid_training_history.csv",
        history_rows,
        ["variant", "epoch", "loss", "triplet_loss", "ce_loss", "bg_neg_loss", "gem_p"],
    )
    write_csv(
        output_dir / "proposal_reid_variant_summary.csv",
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
    write_csv(
        output_dir / "proposal_match_detail_train.csv",
        train_match_rows,
        ["action_id", "source_id", "frame_id", "proposal_index", "score", "class_id", "matched_track_id", "matched_iou"],
    )
    write_csv(
        output_dir / "proposal_match_detail_test.csv",
        test_match_rows,
        ["action_id", "source_id", "frame_id", "proposal_index", "score", "class_id", "matched_track_id", "matched_iou"],
    )

    print("=" * 96)
    print(f"saved: {output_dir / 'proposal_reid_variant_summary.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
