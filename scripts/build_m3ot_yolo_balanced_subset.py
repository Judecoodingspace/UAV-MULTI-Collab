#!/usr/bin/env python3
"""Build a balanced M3OT YOLO train/val subset list.

The converted M3OT YOLO dataset stores images in sequence folders named like
``1_rgb_1-01`` and ``2_ir_2-09T``. This helper samples an equal number of images
from each source/modality prefix and writes YOLO-compatible train/val lists.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a balanced M3OT YOLO subset.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-group", type=int, default=1024)
    parser.add_argument("--val-per-group", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--groups", nargs="+", default=["1_rgb", "1_ir", "2_rgb", "2_ir"])
    return parser.parse_args()


def _read_list(path: Path) -> List[Path]:
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _group_key(path: Path) -> str:
    parent = path.parent.name
    parts = parent.split("_", 2)
    if len(parts) < 2:
        return parent
    return f"{parts[0]}_{parts[1]}"


def _sample_by_group(paths: Iterable[Path], *, groups: List[str], per_group: int, rng: random.Random) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for path in paths:
        key = _group_key(path)
        if key in groups:
            grouped[key].append(path)

    out: Dict[str, List[Path]] = {}
    for group in groups:
        items = sorted(grouped.get(group, []))
        if len(items) < per_group:
            raise RuntimeError(f"Group {group!r} has {len(items)} images, fewer than requested {per_group}.")
        selected = rng.sample(items, per_group)
        out[group] = sorted(selected)
    return out


def _write_list(path: Path, grouped: Dict[str, List[Path]], groups: List[str]) -> int:
    rows: List[str] = []
    for group in groups:
        rows.extend(str(item) for item in grouped[group])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    args = _parse_args()
    if args.train_per_group <= 0 or args.val_per_group <= 0:
        raise ValueError("per-group counts must be positive")

    dataset_root = args.dataset_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    train_grouped = _sample_by_group(
        _read_list(dataset_root / "train.txt"),
        groups=list(args.groups),
        per_group=args.train_per_group,
        rng=rng,
    )
    val_grouped = _sample_by_group(
        _read_list(dataset_root / "val.txt"),
        groups=list(args.groups),
        per_group=args.val_per_group,
        rng=rng,
    )

    train_count = _write_list(output_dir / "train.txt", train_grouped, list(args.groups))
    val_count = _write_list(output_dir / "val.txt", val_grouped, list(args.groups))

    yaml_text = "\n".join(
        [
            f"path: {dataset_root}",
            f"train: {output_dir / 'train.txt'}",
            f"val: {output_dir / 'val.txt'}",
            "names:",
            "  0: vehicle",
            "",
        ]
    )
    (output_dir / "m3ot_vehicle_balanced.yaml").write_text(yaml_text, encoding="utf-8")

    with (output_dir / "subset_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["split", "group", "images"])
        writer.writeheader()
        for split, grouped in [("train", train_grouped), ("val", val_grouped)]:
            for group in args.groups:
                writer.writerow({"split": split, "group": group, "images": len(grouped[group])})

    print(f"train_images={train_count}")
    print(f"val_images={val_count}")
    print(f"yaml={output_dir / 'm3ot_vehicle_balanced.yaml'}")


if __name__ == "__main__":
    main()
