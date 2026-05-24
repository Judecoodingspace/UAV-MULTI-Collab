#!/usr/bin/env python3
"""Select a validation-set threshold for M3OT promotion calibrator actions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select M3OT calibrator threshold from validation summary.")
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--rule",
        choices=["max_f1_precision_floor", "promoted_budget", "match_baseline_precision"],
        default="max_f1_precision_floor",
    )
    parser.add_argument("--precision-floor", type=float, default=0.745)
    parser.add_argument("--promoted-budget", type=float, default=0.20)
    parser.add_argument("--baseline-action-id", default="REID_B3_TUNED_Q@0.65")
    parser.add_argument("--baseline-precision-margin", type=float, default=0.0)
    return parser.parse_args()


def _float(row: Dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value != "" else 0.0


def _threshold_from_action(action_id: str) -> float:
    if "@p" not in action_id:
        raise ValueError(f"CAL action lacks @p threshold: {action_id}")
    return float(action_id.rsplit("@p", 1)[1])


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _row_by_action(rows: List[Dict[str, str]], action_id: str) -> Dict[str, str]:
    for row in rows:
        if row.get("action_id") == action_id:
            return row
    raise RuntimeError(f"Baseline action not found: {action_id}")


def _select(
    rows: List[Dict[str, str]],
    *,
    rule: str,
    precision_floor: float,
    promoted_budget: float,
    baseline_action_id: str,
    baseline_precision_margin: float,
) -> Dict[str, Any]:
    cal_rows = [row for row in rows if "_CAL_LOGREG@p" in row.get("action_id", "")]
    if not cal_rows:
        raise RuntimeError("No CAL_LOGREG rows found in summary")

    effective_precision_floor = float(precision_floor)
    if rule == "match_baseline_precision":
        baseline = _row_by_action(rows, baseline_action_id)
        effective_precision_floor = _float(baseline, "precision") + float(baseline_precision_margin)

    precision_eligible = [row for row in cal_rows if _float(row, "precision") >= effective_precision_floor]
    eligible = precision_eligible
    if rule == "promoted_budget":
        eligible = [
            row
            for row in precision_eligible
            if _float(row, "mean_promoted_count") <= float(promoted_budget)
        ]
    constraint_satisfied = bool(eligible)

    def key(row: Dict[str, str]) -> tuple[float, float, float, float]:
        if rule == "promoted_budget":
            return (
                _float(row, "f1"),
                _float(row, "recall"),
                _float(row, "precision"),
                _threshold_from_action(row["action_id"]),
            )
        return (
            _float(row, "f1"),
            _float(row, "recall"),
            -_float(row, "mean_promoted_count"),
            _threshold_from_action(row["action_id"]),
        )

    fallback_reason = ""
    if eligible:
        selected = max(eligible, key=key)
    elif rule == "promoted_budget" and precision_eligible:
        fallback_reason = "no_candidate_met_promoted_budget_selected_lowest_promoted_precision_eligible"
        selected = min(
            precision_eligible,
            key=lambda row: (
                _float(row, "mean_promoted_count"),
                -_float(row, "precision"),
                -_float(row, "f1"),
                -_threshold_from_action(row["action_id"]),
            ),
        )
    elif rule == "match_baseline_precision":
        fallback_reason = "no_candidate_met_baseline_precision_selected_highest_precision"
        selected = max(
            cal_rows,
            key=lambda row: (
                _float(row, "precision"),
                _float(row, "f1"),
                _float(row, "recall"),
                _threshold_from_action(row["action_id"]),
            ),
        )
    else:
        fallback_reason = "no_candidate_met_constraints_selected_highest_f1"
        selected = max(cal_rows, key=key)
    return {
        "selected_action_id": selected["action_id"],
        "selected_probability_threshold": _threshold_from_action(selected["action_id"]),
        "constraint_satisfied": constraint_satisfied,
        "rule": rule,
        "precision_floor": effective_precision_floor,
        "requested_precision_floor": float(precision_floor),
        "promoted_budget": float(promoted_budget),
        "baseline_action_id": baseline_action_id,
        "baseline_precision_margin": float(baseline_precision_margin),
        "selection_rule": (
            "max_f1_with_precision_floor_tiebreak_recall_low_promoted_high_threshold"
            if rule != "promoted_budget"
            else "max_f1_with_precision_floor_and_promoted_budget_tiebreak_recall_precision_high_threshold"
        ),
        "selected_metrics": {
            "precision": _float(selected, "precision"),
            "recall": _float(selected, "recall"),
            "f1": _float(selected, "f1"),
            "mean_promoted_count": _float(selected, "mean_promoted_count"),
        },
        "fallback_reason": fallback_reason,
        "candidate_count": len(cal_rows),
        "eligible_count": len(eligible),
        "precision_eligible_count": len(precision_eligible),
    }


def main() -> None:
    args = _parse_args()
    rows = _read_rows(args.summary_csv)
    payload = _select(
        rows,
        rule=str(args.rule),
        precision_floor=float(args.precision_floor),
        promoted_budget=float(args.promoted_budget),
        baseline_action_id=str(args.baseline_action_id),
        baseline_precision_margin=float(args.baseline_precision_margin),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
