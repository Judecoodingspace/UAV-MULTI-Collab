#!/usr/bin/env python3
"""
Minimal deployable V-only ridge predictor for DroneVehicle.

This script uses ONLY OpenCV + numpy (no PyTorch, no YOLO, no sklearn) and
predicts whether a given image should trigger B2_RECALL / B3_TUNED backend
semantic fusion.

Usage:
    python scripts/predict_v_trigger.py /path/to/image.jpg

Returns:
    json with prediction, utility estimates, and feature values.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Pre-trained coefficients from DroneVehicle full-val experiment
# exp_20260509_002, seed=37, fraction=0.40, budget=0.60, policy=ridge_V_budgeted
# These are the coefficients for B2_RECALL and B3_TUNED respectively.
# ---------------------------------------------------------------------------

# Alpha used in ridge solve (fixed at 1.0 in current script)
ALPHA = 1.0

# Feature names (must match the sorted dictionary keys from _image_quality_features)
FEATURE_NAMES = sorted([
    "img_brightness_mean", "img_brightness_std", "img_contrast_p95_p05",
    "img_laplacian_var", "img_laplacian_log", "img_edge_density",
    "img_saturation_mean", "img_saturation_std",
    "img_value_mean", "img_value_std",
    "img_dark_channel_mean", "img_dark_channel_p90",
    "img_black_pixel_fraction", "img_dark_pixel_fraction", "img_bright_pixel_fraction",
    "img_haze_proxy", "img_occlusion_proxy",
])

# Corrected calibration feature means (x_mean) and standard deviations (x_std)
# Computed from the DroneVehicle full-val calibration set (seed=37, fraction=0.40)
# for standardization: x_norm = (x - x_mean) / x_std
X_MEAN = [
    0.1185022342228890,   # img_black_pixel_fraction
    0.4588220417499542,   # img_bright_pixel_fraction
    0.6325497633625269,   # img_brightness_mean
    0.3506697736376973,   # img_brightness_std
    0.8127500437237602,   # img_contrast_p95_p05
    0.6101315453925212,   # img_dark_channel_mean
    0.6004020537427725,   # img_dark_channel_p90
    0.1994197675913969,   # img_dark_pixel_fraction
    0.0510442180649179,   # img_edge_density
    1.7532380300193745,   # img_haze_proxy
    6.5405381912723331,   # img_laplacian_log
    738.0029923982231670, # img_laplacian_var
    0.1477472478009723,   # img_occlusion_proxy
    0.1313780618588315,   # img_saturation_mean
    0.1620340482900720,   # img_saturation_std
    0.6455092916364051,   # img_value_mean
    0.3393987926870981,   # img_value_std
]

X_STD = [
    0.1895015865306923,   # img_black_pixel_fraction
    0.0075461606162066,   # img_bright_pixel_fraction
    0.1109199162797726,   # img_brightness_mean
    0.0948528596389936,   # img_brightness_std
    0.1657212359327909,   # img_contrast_p95_p05
    0.1103918363253546,   # img_dark_channel_mean
    1.0000000000000000,   # img_dark_channel_p90
    0.2118727883700828,   # img_dark_pixel_fraction
    0.0317419026467739,   # img_edge_density
    0.6360600054087558,   # img_haze_proxy
    0.3777205613049666,   # img_laplacian_log
    406.5224532997058873, # img_laplacian_var
    0.1990129312789241,   # img_occlusion_proxy
    0.1020315163741733,   # img_saturation_mean
    0.1038831120015203,   # img_saturation_std
    0.1113305886062342,   # img_value_mean
    0.0951584708939627,   # img_value_std
]

# Corrected ridge coefficients for B2_RECALL (from DroneVehicle full-val, seed=37, fraction=0.40)
# Weight values match model_coefficients.csv exactly
W_B2 = [
    -0.1162999154,   # img_black_pixel_fraction
    -0.0069091216,   # img_bright_pixel_fraction
     0.0532096202,   # img_brightness_mean
     0.0894815454,   # img_brightness_std
    -0.0126193738,   # img_contrast_p95_p05
     0.0335197144,   # img_dark_channel_mean
     0.0000000000,   # img_dark_channel_p90
    -0.0523118437,   # img_dark_pixel_fraction
     0.0093237407,   # img_edge_density
     0.0688206650,   # img_haze_proxy
    -0.0072139693,   # img_laplacian_log
     0.0120118903,   # img_laplacian_var
    -0.0323486169,   # img_occlusion_proxy
    -0.0180268012,   # img_saturation_mean
     0.0722593812,   # img_saturation_std
    -0.0708399441,   # img_value_mean
     0.0270649877,   # img_value_std
]

# Ridge coefficients for B3_TUNED (trained on standardized features)
W_B3 = [
     0.0028120741,   # img_black_pixel_fraction
    -0.0064730628,   # img_bright_pixel_fraction
     0.0123457698,   # img_brightness_mean
     0.0292903705,   # img_brightness_std
    -0.0153081897,   # img_contrast_p95_p05
    -0.0310752994,   # img_dark_channel_mean
     0.0000000000,   # img_dark_channel_p90
     0.0129674202,   # img_dark_pixel_fraction
    -0.0001841155,   # img_edge_density
     0.0182660181,   # img_haze_proxy
    -0.0020227552,   # img_laplacian_log
     0.0044624212,   # img_laplacian_var
    -0.0121498502,   # img_occlusion_proxy
     0.0081677474,   # img_saturation_mean
    -0.0057329441,   # img_saturation_std
     0.0283631873,   # img_value_mean
     0.0140930086,   # img_value_std
]

# Calibration target means (y_mean, appended to the weight vector as intercept)
INTERCEPT_B2 = 0.0229587547
INTERCEPT_B3 = -0.0055714549

# Trigger threshold (from calibration - will be overridden by budget constraint)
THRESHOLD = 0.015262


# ---------------------------------------------------------------------------
# V feature extraction (identical to _image_quality_features in the script)
# ---------------------------------------------------------------------------

def extract_v_features(image_path: Path, img_w: int = 640, img_h: int = 640) -> Dict[str, float]:
    """Extract 17 image-quality proxy features from a single image."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    resized = cv2.resize(bgr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    resized_f = resized.astype(np.float32) / 255.0
    dark_channel = np.min(resized_f, axis=2)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 50, 150)
    brightness_std = float(gray_f.std())
    dark_channel_mean = float(dark_channel.mean())
    edge_density = float((edges > 0).mean())

    features = {
        "img_brightness_mean": float(gray_f.mean()),
        "img_brightness_std": brightness_std,
        "img_contrast_p95_p05": float(np.percentile(gray_f, 95) - np.percentile(gray_f, 5)),
        "img_laplacian_var": laplacian_var,
        "img_laplacian_log": float(math.log1p(max(laplacian_var, 0.0))),
        "img_edge_density": edge_density,
        "img_saturation_mean": float(saturation.mean()),
        "img_saturation_std": float(saturation.std()),
        "img_value_mean": float(value.mean()),
        "img_value_std": float(value.std()),
        "img_dark_channel_mean": dark_channel_mean,
        "img_dark_channel_p90": float(np.percentile(dark_channel, 90)),
        "img_black_pixel_fraction": float((gray < 20).mean()),
        "img_dark_pixel_fraction": float((gray < 50).mean()),
        "img_bright_pixel_fraction": float((gray > 220).mean()),
        "img_haze_proxy": dark_channel_mean / max(brightness_std + edge_density, 1e-6),
        "img_occlusion_proxy": float((gray < 30).mean()) * max(0.0, 1.0 - edge_density),
    }
    return features


# ---------------------------------------------------------------------------
# Ridge prediction
# ---------------------------------------------------------------------------

def ridge_predict(features: Dict[str, float], w: list, x_mean: list, x_std: list, intercept: float) -> float:
    """Standardized ridge prediction: y = ((x - x_mean) / x_std) · w + intercept."""
    x_vec = np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)
    x_mean_vec = np.array(x_mean, dtype=np.float64)
    x_std_vec = np.array(x_std, dtype=np.float64)
    w_vec = np.array(w, dtype=np.float64)
    x_norm = (x_vec - x_mean_vec) / x_std_vec
    return float(np.dot(x_norm, w_vec) + intercept)


# ---------------------------------------------------------------------------
# Main trigger logic
# ---------------------------------------------------------------------------

def predict_action(image_path: Path) -> dict:
    """Predict whether and which backend fusion action to trigger."""
    features = extract_v_features(image_path)

    utility_b2 = ridge_predict(features, W_B2, X_MEAN, X_STD, INTERCEPT_B2)
    utility_b3 = ridge_predict(features, W_B3, X_MEAN, X_STD, INTERCEPT_B3)

    best_utility = max(utility_b2, utility_b3)
    if best_utility > THRESHOLD:
        action = "B2_RECALL" if utility_b2 >= utility_b3 else "B3_TUNED"
    else:
        action = "none"

    return {
        "image": str(image_path),
        "action": action,
        "utility_b2": round(utility_b2, 6),
        "utility_b3": round(utility_b3, 6),
        "trigger_threshold": THRESHOLD,
        "triggered": action != "none",
        "features": {k: round(v, 6) for k, v in features.items()},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="V-only ridge trigger predictor")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--json", action="store_true", default=True, help="Output JSON")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        print(json.dumps({"error": f"File not found: {args.image}"}))
        sys.exit(1)

    result = predict_action(image_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
