from __future__ import annotations

import re
from typing import Literal

import cv2
import numpy as np


DegradationScenario = Literal[
    "clean",
    "blur_light",
    "blur_heavy",
    "dark_light",
    "dark_heavy",
    "downscale_0.5",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
]


SUPPORTED_DEGRADATION_SCENARIOS = (
    "clean",
    "blur_light",
    "blur_heavy",
    "dark_light",
    "dark_heavy",
    "downscale_0.5",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
)

_BLUR_KERNEL_RE = re.compile(r"^blur_k(?P<kernel>\d{2})$")
_FOG_STRENGTH_RE = re.compile(r"^fog_s(?P<strength>\d{3})$")


def _clip_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def apply_motion_blur(image: np.ndarray, *, kernel_size: int) -> np.ndarray:
    kernel_size = max(3, int(kernel_size) | 1)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / float(kernel_size)
    return cv2.filter2D(image, -1, kernel)


def apply_darkening(image: np.ndarray, *, factor: float) -> np.ndarray:
    return _clip_uint8(image.astype(np.float32) * float(factor))


def apply_downscale(image: np.ndarray, *, scale: float) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max(min(float(scale), 1.0), 0.05)
    small_w = max(1, int(round(w * scale)))
    small_h = max(1, int(round(h * scale)))
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_fog(image: np.ndarray, *, strength: float = 0.35) -> np.ndarray:
    strength = max(0.0, min(float(strength), 1.0))
    gray = cv2.GaussianBlur(image, (0, 0), sigmaX=7.0, sigmaY=7.0)
    white = np.full_like(image, 255)
    foggy = cv2.addWeighted(gray, 1.0 - strength, white, strength, 0.0)
    return _clip_uint8(foggy)


def apply_occlusion(image: np.ndarray, *, view_id: str = "") -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    if view_id == "uav_center_crop_090":
        rects = ((0.38, 0.35, 0.62, 0.55),)
    elif view_id == "uav_shifted_crop_090":
        rects = ((0.12, 0.50, 0.40, 0.70),)
    else:
        rects = ((0.55, 0.25, 0.78, 0.45),)
    for x1r, y1r, x2r, y2r in rects:
        x1 = int(round(x1r * w))
        y1 = int(round(y1r * h))
        x2 = int(round(x2r * w))
        y2 = int(round(y2r * h))
        cv2.rectangle(out, (x1, y1), (x2, y2), color=(35, 35, 35), thickness=-1)
    return out


def scenario_for_view(scenario: str, *, view_id: str) -> str:
    if scenario != "mixed":
        return scenario
    if view_id == "uav_identity":
        return "blur_light"
    if view_id == "uav_center_crop_090":
        return "dark_light"
    if view_id == "uav_shifted_crop_090":
        return "occlusion"
    return "fog"


def _parse_blur_kernel(scenario: str) -> int | None:
    match = _BLUR_KERNEL_RE.match(str(scenario))
    if match is None:
        return None
    kernel_size = int(match.group("kernel"))
    return max(3, kernel_size | 1)


def _parse_fog_strength(scenario: str) -> float | None:
    match = _FOG_STRENGTH_RE.match(str(scenario))
    if match is None:
        return None
    return max(0.0, min(float(int(match.group("strength"))) / 100.0, 1.0))


def is_supported_degradation_scenario(scenario: str) -> bool:
    scenario = str(scenario)
    return (
        scenario in SUPPORTED_DEGRADATION_SCENARIOS
        or _parse_blur_kernel(scenario) is not None
        or _parse_fog_strength(scenario) is not None
    )


def apply_degradation(image: np.ndarray, *, scenario: str, view_id: str = "") -> np.ndarray:
    resolved = scenario_for_view(str(scenario), view_id=view_id)
    if resolved == "clean":
        return image
    blur_kernel = _parse_blur_kernel(resolved)
    if blur_kernel is not None:
        return apply_motion_blur(image, kernel_size=blur_kernel)
    fog_strength = _parse_fog_strength(resolved)
    if fog_strength is not None:
        return apply_fog(image, strength=fog_strength)
    if resolved == "blur_light":
        return apply_motion_blur(image, kernel_size=5)
    if resolved == "blur_heavy":
        return apply_motion_blur(image, kernel_size=11)
    if resolved == "dark_light":
        return apply_darkening(image, factor=0.60)
    if resolved == "dark_heavy":
        return apply_darkening(image, factor=0.35)
    if resolved == "downscale_0.5":
        return apply_downscale(image, scale=0.5)
    if resolved == "downscale_0.25":
        return apply_downscale(image, scale=0.25)
    if resolved == "fog":
        return apply_fog(image, strength=0.35)
    if resolved == "occlusion":
        return apply_occlusion(image, view_id=view_id)
    raise ValueError(f"Unsupported degradation scenario: {scenario!r}")
