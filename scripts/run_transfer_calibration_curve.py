#!/usr/bin/env python3
"""Run and aggregate DroneVehicle source-to-target calibration curve experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260508_002_dronevehicle_calibration_curve_n300"
)
DEFAULT_SOURCE_BACKEND_ROOT = REPO_ROOT / "outputs" / "backend_review" / "20260419_visdrone_b3_tuned_formal_n100"
DEFAULT_TARGET_BACKEND_ROOT = (
    REPO_ROOT
    / "outputs"
    / "backend_review"
    / "20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned"
)
DEFAULT_SOURCE_GT = REPO_ROOT / "data" / "visdrone_det_yolo"
DEFAULT_TARGET_GT = REPO_ROOT / "data" / "dronevehicle_yolo"
DEFAULT_SOURCE_LATENT_CACHE = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260506_002_yolo_latent_image_predictor"
    / "yolo_latent_features.csv"
)
DEFAULT_TARGET_LATENT_CACHE = (
    REPO_ROOT
    / "outputs"
    / "communication_selector"
    / "exp_20260507_004_dronevehicle_predictor_transfer_n300_latent"
    / "yolo_latent_features.csv"
)
DEFAULT_SCENARIOS = (
    "clean",
    "blur_heavy",
    "dark_heavy",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
)
DEFAULT_FRACTIONS = (0.0, 0.05, 0.10, 0.20, 0.40)
DEFAULT_SEEDS = (11, 23, 37, 51, 73)
DEFAULT_UTILITY_THRESHOLD_GRID = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)
SUCCESS_MIN_UTILITY = 0.05
SUCCESS_MIN_CAPTURE = 0.55
SUCCESS_MAX_FALSE_TRIGGER = 0.40
SUCCESS_MAX_TRIGGER = 0.70
SUMMARY_NUMERIC_FIELDS = (
    "mean_true_utility",
    "oracle_capture_rate",
    "predictor_trigger_rate",
    "false_trigger_rate",
    "false_trigger_per_trigger_rate",
    "action_accuracy",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DroneVehicle transfer calibration curve.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--predictor-script", type=Path, default=REPO_ROOT / "scripts" / "run_image_level_gain_prediction.py")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--fractions", type=float, nargs="+", default=list(DEFAULT_FRACTIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--source-backend-root", type=Path, default=DEFAULT_SOURCE_BACKEND_ROOT)
    parser.add_argument("--target-backend-root", type=Path, default=DEFAULT_TARGET_BACKEND_ROOT)
    parser.add_argument("--source-gt-yolo-dir", type=Path, default=DEFAULT_SOURCE_GT)
    parser.add_argument("--target-gt-yolo-dir", type=Path, default=DEFAULT_TARGET_GT)
    parser.add_argument("--source-latent-cache-csv", type=Path, default=DEFAULT_SOURCE_LATENT_CACHE)
    parser.add_argument("--target-latent-cache-csv", type=Path, default=DEFAULT_TARGET_LATENT_CACHE)
    parser.add_argument("--latent-device", type=str, default="cpu")
    parser.add_argument("--no-latent", action="store_true")
    parser.add_argument("--source-scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--target-scenario", nargs="+", default=["clean"])
    parser.add_argument("--utility-threshold-grid", type=float, nargs="+", default=list(DEFAULT_UTILITY_THRESHOLD_GRID))
    parser.add_argument("--max-images-per-scenario", type=int, default=0)
    parser.add_argument("--yolo-config-dir", type=str, default="/tmp")
    parser.add_argument("--rerun", action="store_true", help="Re-run even when the expected summary CSV already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and aggregate existing outputs without running.")
    parser.add_argument("--stream-output", action="store_true", help="Stream child predictor output instead of writing run logs.")
    return parser.parse_args()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(value) for key, value in row.items()})


def _fraction_tag(fraction: float) -> str:
    return f"{int(round(float(fraction) * 100.0)):03d}"


def _run_dir(output_dir: Path, fraction: float, seed: int) -> Path:
    return output_dir / "runs" / f"fraction_{_fraction_tag(fraction)}_seed_{int(seed):03d}"


def _eval_prefix(fraction: float) -> str:
    return "transfer_zero_shot" if abs(float(fraction)) <= 1e-12 else "transfer_target_calibrated"


def _is_success(row: Mapping[str, Any]) -> bool:
    return (
        _safe_float(row.get("mean_true_utility")) >= SUCCESS_MIN_UTILITY
        and _safe_float(row.get("oracle_capture_rate")) >= SUCCESS_MIN_CAPTURE
        and _safe_float(row.get("false_trigger_rate")) <= SUCCESS_MAX_FALSE_TRIGGER
        and _safe_float(row.get("predictor_trigger_rate", row.get("trigger_rate"))) <= SUCCESS_MAX_TRIGGER
    )


def _build_command(args: argparse.Namespace, *, fraction: float, seed: int, run_dir: Path) -> List[str]:
    command = [
        args.python,
        str(args.predictor_script),
        "--backend-root",
        str(args.source_backend_root),
        "--gt-yolo-dir",
        str(args.source_gt_yolo_dir),
        "--gt-split",
        "val",
        "--gt-category-id",
        "3",
        "--pred-class-id",
        "3",
        "--scenario",
        *[str(item) for item in args.source_scenarios],
        "--transfer-target-backend-root",
        str(args.target_backend_root),
        "--transfer-target-scenario",
        *[str(item) for item in args.target_scenario],
        "--transfer-target-gt-yolo-dir",
        str(args.target_gt_yolo_dir),
        "--transfer-target-gt-split",
        "val",
        "--transfer-target-gt-category-id",
        "0",
        "--transfer-target-pred-class-id",
        "3",
        "--transfer-target-pred-class-ids",
        "3",
        "4",
        "5",
        "8",
        "--output-dir",
        str(run_dir),
        "--seed",
        str(int(seed)),
        "--transfer-target-calibration-fraction",
        f"{float(fraction):.8g}",
        "--utility-threshold-grid",
        *[f"{float(value):.8g}" for value in args.utility_threshold_grid],
    ]
    if int(args.max_images_per_scenario) > 0:
        command.extend(["--max-images-per-scenario", str(int(args.max_images_per_scenario))])
    if not args.no_latent:
        command.extend(
            [
                "--enable-yolo-latent-features",
                "--latent-cache-csv",
                str(args.source_latent_cache_csv),
                "--transfer-target-latent-cache-csv",
                str(args.target_latent_cache_csv),
                "--latent-device",
                str(args.latent_device),
            ]
        )
    return command


def _run_one(args: argparse.Namespace, *, fraction: float, seed: int) -> None:
    run_dir = _run_dir(args.output_dir.expanduser().resolve(), fraction, seed)
    prefix = _eval_prefix(fraction)
    expected_summary = run_dir / f"{prefix}_policy_summary.csv"
    if expected_summary.is_file() and not args.rerun:
        print(f"skip existing: {run_dir}")
        return
    command = _build_command(args, fraction=fraction, seed=seed, run_dir=run_dir)
    print(" ".join(command))
    if args.dry_run:
        return
    env = os.environ.copy()
    env["YOLO_CONFIG_DIR"] = str(args.yolo_config_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.stream_output:
        subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
        return
    log_path = run_dir / "driver_subprocess.log"
    with log_path.open("w", encoding="utf-8") as log_fh:
        try:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError:
            print(f"failed run log: {log_path}")
            print(log_path.read_text(encoding="utf-8", errors="replace")[-4000:])
            raise


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return mean(values), pstdev(values) if len(values) > 1 else 0.0


def collect_results(output_dir: Path, *, fractions: Sequence[float], seeds: Sequence[int]) -> Dict[str, List[Dict[str, Any]]]:
    output_dir = output_dir.expanduser().resolve()
    summary_rows: List[Dict[str, Any]] = []
    false_rows: List[Dict[str, Any]] = []
    confusion_inputs: List[Dict[str, Any]] = []
    for fraction in fractions:
        prefix = _eval_prefix(fraction)
        for seed in seeds:
            run_dir = _run_dir(output_dir, fraction, seed)
            false_by_policy = {
                row.get("policy_id", ""): row
                for row in _read_csv(run_dir / f"{prefix}_false_trigger_summary.csv")
            }
            for row in _read_csv(run_dir / f"{prefix}_policy_summary.csv"):
                policy_id = row.get("policy_id", "")
                false_row = false_by_policy.get(policy_id, {})
                enriched: Dict[str, Any] = {
                    "calibration_fraction": float(fraction),
                    "seed": int(seed),
                    "eval_prefix": prefix,
                    "run_dir": str(run_dir),
                    **row,
                    "false_trigger_rate": false_row.get("false_trigger_rate", "0"),
                    "false_trigger_per_trigger_rate": false_row.get("false_trigger_per_trigger_rate", "0"),
                    "false_trigger_count": false_row.get("false_trigger_count", "0"),
                    "meets_success": False,
                }
                enriched["meets_success"] = _is_success(enriched)
                summary_rows.append(enriched)
            for row in false_by_policy.values():
                false_rows.append(
                    {
                        "calibration_fraction": float(fraction),
                        "seed": int(seed),
                        "eval_prefix": prefix,
                        "run_dir": str(run_dir),
                        **row,
                    }
                )
            for row in _read_csv(run_dir / f"{prefix}_action_confusion.csv"):
                confusion_inputs.append(
                    {
                        "calibration_fraction": float(fraction),
                        "seed": int(seed),
                        "eval_prefix": prefix,
                        **row,
                    }
                )

    rank_rows = _policy_rank_rows(summary_rows)
    confusion_rows = _aggregate_confusion_rows(confusion_inputs)
    _write_csv(output_dir / "calibration_curve_summary.csv", summary_rows)
    _write_csv(output_dir / "false_trigger_curve_summary.csv", false_rows)
    _write_csv(output_dir / "policy_rank_summary.csv", rank_rows)
    _write_csv(output_dir / "action_confusion_summary.csv", confusion_rows)
    return {
        "calibration_curve_summary": summary_rows,
        "false_trigger_curve_summary": false_rows,
        "policy_rank_summary": rank_rows,
        "action_confusion_summary": confusion_rows,
    }


def _policy_rank_rows(summary_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[float, str], List[Mapping[str, Any]]] = {}
    for row in summary_rows:
        key = (_safe_float(row.get("calibration_fraction")), str(row.get("policy_id", "")))
        grouped.setdefault(key, []).append(row)
    out: List[Dict[str, Any]] = []
    for (fraction, policy_id), rows in sorted(grouped.items()):
        item: Dict[str, Any] = {
            "calibration_fraction": fraction,
            "policy_id": policy_id,
            "n_runs": len(rows),
            "success_count": sum(1 for row in rows if str(row.get("meets_success", "")).lower() == "true" or row.get("meets_success") is True),
        }
        item["success_rate"] = item["success_count"] / float(len(rows)) if rows else 0.0
        for field in SUMMARY_NUMERIC_FIELDS:
            values = [_safe_float(row.get(field)) for row in rows]
            value_mean, value_std = _mean_std(values)
            item[f"mean_{field}"] = value_mean
            item[f"std_{field}"] = value_std
        out.append(item)
    by_fraction: Dict[float, List[Dict[str, Any]]] = {}
    for row in out:
        by_fraction.setdefault(float(row["calibration_fraction"]), []).append(row)
    for rows in by_fraction.values():
        rows.sort(key=lambda row: float(row["mean_mean_true_utility"]), reverse=True)
        for rank, row in enumerate(rows, start=1):
            row["rank_by_mean_utility"] = rank
    return sorted(out, key=lambda row: (float(row["calibration_fraction"]), int(row["rank_by_mean_utility"])))


def _aggregate_confusion_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[float, str, str, str], List[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            _safe_float(row.get("calibration_fraction")),
            str(row.get("policy_id", "")),
            str(row.get("oracle_action", "")),
            str(row.get("selected_action", "")),
        )
        grouped.setdefault(key, []).append(row)
    out: List[Dict[str, Any]] = []
    for (fraction, policy_id, oracle_action, selected_action), group_rows in sorted(grouped.items()):
        fractions_of_policy = [_safe_float(row.get("fraction_of_policy")) for row in group_rows]
        fractions_within_oracle = [_safe_float(row.get("fraction_within_oracle_action")) for row in group_rows]
        mean_fraction_of_policy, std_fraction_of_policy = _mean_std(fractions_of_policy)
        mean_fraction_within_oracle, std_fraction_within_oracle = _mean_std(fractions_within_oracle)
        out.append(
            {
                "calibration_fraction": fraction,
                "policy_id": policy_id,
                "oracle_action": oracle_action,
                "selected_action": selected_action,
                "n_runs": len(group_rows),
                "total_count": sum(int(round(_safe_float(row.get("count")))) for row in group_rows),
                "mean_fraction_of_policy": mean_fraction_of_policy,
                "std_fraction_of_policy": std_fraction_of_policy,
                "mean_fraction_within_oracle_action": mean_fraction_within_oracle,
                "std_fraction_within_oracle_action": std_fraction_within_oracle,
            }
        )
    return out


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "fractions": [float(value) for value in args.fractions],
        "seeds": [int(value) for value in args.seeds],
        "source_backend_root": str(args.source_backend_root),
        "target_backend_root": str(args.target_backend_root),
        "source_latent_cache_csv": str(args.source_latent_cache_csv),
        "target_latent_cache_csv": str(args.target_latent_cache_csv),
        "utility_threshold_grid": [float(value) for value in args.utility_threshold_grid],
        "success_criteria": {
            "mean_true_utility_min": SUCCESS_MIN_UTILITY,
            "oracle_capture_rate_min": SUCCESS_MIN_CAPTURE,
            "false_trigger_rate_max": SUCCESS_MAX_FALSE_TRIGGER,
            "predictor_trigger_rate_max": SUCCESS_MAX_TRIGGER,
        },
    }
    (output_dir / "calibration_curve_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for fraction in args.fractions:
        for seed in args.seeds:
            _run_one(args, fraction=float(fraction), seed=int(seed))
    results = collect_results(output_dir, fractions=args.fractions, seeds=args.seeds)
    print(f"saved: {output_dir}")
    for name, rows in results.items():
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
