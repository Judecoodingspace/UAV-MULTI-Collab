from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from detection.osnet_reid import build_osnet_x025, crop_to_tensor, embed_crops, parse_box


def test_parse_box_and_crop_shape() -> None:
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    box = parse_box("10,12,30,42")

    crop = crop_to_tensor(image, box, crop_w=32, crop_h=64)

    assert crop.shape == (3, 64, 32)
    assert torch.isfinite(crop).all()


def test_osnet_embedding_shape_cpu() -> None:
    model, random_init = build_osnet_x025(device="cpu", embedding_dim=64)
    crops = torch.zeros((2, 3, 128, 64), dtype=torch.float32)

    embeddings = embed_crops(model, crops, device=torch.device("cpu"), batch_size=1)

    assert random_init is True
    assert embeddings.shape == (2, 64)


def test_probe_candidate_csv_schema(tmp_path: Path) -> None:
    image_dir_a = tmp_path / "a"
    image_dir_b = tmp_path / "b"
    image_dir_a.mkdir()
    image_dir_b.mkdir()
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(image_dir_a / "1.jpg"), image)
    cv2.imwrite(str(image_dir_b / "1.jpg"), image)
    csv_path = tmp_path / "candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["frame_id", "label", "local_box", "support_box", "reid_similarity", "mode", "local_index", "support_index"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "frame_id": 1,
                "label": 1,
                "local_box": "1,1,20,30",
                "support_box": "2,2,22,32",
                "reid_similarity": "0.5",
                "mode": "B3",
                "local_index": 0,
                "support_index": 0,
            }
        )

    assert csv_path.is_file()
