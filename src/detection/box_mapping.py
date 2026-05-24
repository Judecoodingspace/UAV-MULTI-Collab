from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


BoxXYXY = Tuple[float, float, float, float]


@dataclass(frozen=True)
class PointMapping:
    """Map image-plane points from one source coordinate frame to another."""

    kind: str
    coef_x: Tuple[float, ...]
    coef_y: Tuple[float, ...]
    source_id: str = ""
    target_id: str = ""
    image_width: int = 640
    image_height: int = 512

    def feature_count(self) -> int:
        return len(_point_features(self.kind, 0.0, 0.0))

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        features = _point_features(self.kind, float(x), float(y))
        if len(features) != len(self.coef_x) or len(features) != len(self.coef_y):
            raise ValueError(
                f"Mapping {self.kind!r} expects {len(features)} coefficients, "
                f"got {len(self.coef_x)} and {len(self.coef_y)}"
            )
        mapped_x = float(sum(value * coef for value, coef in zip(features, self.coef_x)))
        mapped_y = float(sum(value * coef for value, coef in zip(features, self.coef_y)))
        return mapped_x, mapped_y

    def map_box(self, box: Sequence[float], *, clamp: bool = True) -> BoxXYXY | None:
        x1, y1, x2, y2 = [float(value) for value in box]
        points = [
            self.map_point(x1, y1),
            self.map_point(x2, y1),
            self.map_point(x2, y2),
            self.map_point(x1, y2),
        ]
        xs = [point[0] for point in points if math.isfinite(point[0])]
        ys = [point[1] for point in points if math.isfinite(point[1])]
        if not xs or not ys:
            return None
        mapped = (min(xs), min(ys), max(xs), max(ys))
        if clamp:
            mapped = clamp_box(mapped, width=self.image_width, height=self.image_height)
        if mapped is None:
            return None
        return mapped

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coef_x": list(self.coef_x),
            "coef_y": list(self.coef_y),
        }


def _point_features(kind: str, x: float, y: float) -> Tuple[float, ...]:
    if kind == "identity":
        return (1.0, x, y)
    if kind == "affine":
        return (1.0, x, y)
    if kind == "poly2":
        return (1.0, x, y, x * x, x * y, y * y)
    raise ValueError(f"Unsupported mapping kind: {kind}")


def clamp_box(box: Sequence[float], *, width: int, height: int) -> BoxXYXY | None:
    x1, y1, x2, y2 = [float(value) for value in box]
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def fit_point_mapping(
    source_points: Sequence[tuple[float, float]],
    target_points: Sequence[tuple[float, float]],
    *,
    kind: str,
    source_id: str = "",
    target_id: str = "",
    image_width: int = 640,
    image_height: int = 512,
) -> PointMapping:
    if len(source_points) != len(target_points):
        raise ValueError("source_points and target_points must have the same length")
    if not source_points:
        raise ValueError("at least one point pair is required")
    if kind == "identity":
        return PointMapping(
            kind="identity",
            coef_x=(0.0, 1.0, 0.0),
            coef_y=(0.0, 0.0, 1.0),
            source_id=source_id,
            target_id=target_id,
            image_width=image_width,
            image_height=image_height,
        )

    design = np.asarray([_point_features(kind, x, y) for x, y in source_points], dtype=np.float64)
    target_x = np.asarray([x for x, _ in target_points], dtype=np.float64)
    target_y = np.asarray([y for _, y in target_points], dtype=np.float64)
    min_pairs = design.shape[1]
    if design.shape[0] < min_pairs:
        raise ValueError(f"{kind} requires at least {min_pairs} point pairs, got {design.shape[0]}")
    coef_x, *_ = np.linalg.lstsq(design, target_x, rcond=None)
    coef_y, *_ = np.linalg.lstsq(design, target_y, rcond=None)
    return PointMapping(
        kind=kind,
        coef_x=tuple(float(value) for value in coef_x),
        coef_y=tuple(float(value) for value in coef_y),
        source_id=source_id,
        target_id=target_id,
        image_width=image_width,
        image_height=image_height,
    )


def load_point_mapping(path: Path | str) -> PointMapping:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = payload.get("selected_mapping", payload)
    return PointMapping(
        kind=str(mapping["kind"]),
        source_id=str(mapping.get("source_id", "")),
        target_id=str(mapping.get("target_id", "")),
        image_width=int(mapping.get("image_width", 640)),
        image_height=int(mapping.get("image_height", 512)),
        coef_x=tuple(float(value) for value in mapping["coef_x"]),
        coef_y=tuple(float(value) for value in mapping["coef_y"]),
    )


def write_mapping_bundle(
    path: Path,
    *,
    selected: PointMapping,
    mappings: Iterable[PointMapping],
    diagnostics: Sequence[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selected_mapping": selected.to_dict(),
        "mappings": [mapping.to_dict() for mapping in mappings],
        "diagnostics": list(diagnostics),
        "metadata": dict(metadata),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
