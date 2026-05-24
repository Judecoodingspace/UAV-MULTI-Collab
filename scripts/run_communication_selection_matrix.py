#!/usr/bin/env python3
"""
Run a degradation x fleet-scenario matrix for communication selection.

Outputs aggregate pair-level candidates, per-task selections, trigger summaries,
and selected back-UAV distributions. This script keeps the selector one-step and
contextual: semantic gain comes from communication banks, while link/queue costs
come from the fleet scenario and performance bank.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import load_performance_bank, load_scenario  # noqa: E402
from swarm_selection.communication_selector import (  # noqa: E402
    ActionGuard,
    PairCommunicationCandidate,
    evaluate_pair_communication_candidates,
    load_communication_cost_quality_bank,
    pair_candidate_to_dict,
    select_pair_communication_action,
)


DEFAULT_DEGRADATIONS = [
    "clean",
    "blur_heavy",
    "dark_heavy",
    "downscale_0.25",
    "fog",
    "occlusion",
    "mixed",
]

DEFAULT_SCENARIOS = [
    REPO_ROOT / "configs" / "fleet_scenarios" / "semantic_comm_three_uav_back_queue_tradeoff.json",
    REPO_ROOT / "configs" / "fleet_scenarios" / "three_uav_near_idle_vs_far_busy_no_a4.json",
    REPO_ROOT / "configs" / "fleet_scenarios" / "three_uav_far_medium_link_no_a4.json",
    REPO_ROOT / "configs" / "fleet_scenarios" / "three_uav_far_poor_link_no_a4.json",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fleet x degradation matrix for B3_TUNED communication selection."
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        nargs="*",
        default=DEFAULT_SCENARIOS,
        help="Fleet scenario JSONs. Defaults to the current 4-scenario matrix.",
    )
    parser.add_argument(
        "--degradation-scenario",
        nargs="*",
        default=DEFAULT_DEGRADATIONS,
        help="Degradation scenarios to evaluate.",
    )
    parser.add_argument(
        "--communication-bank-csv",
        type=Path,
        nargs="+",
        default=[
            REPO_ROOT
            / "outputs"
            / "communication_selector"
            / "20260429_visdrone_b3_tuned"
            / "communication_cost_quality_bank.csv"
        ],
    )
    parser.add_argument(
        "--performance-bank-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "swarm_selection" / "performance_bank.csv",
    )
    parser.add_argument("--action-id", nargs="+", default=["B3_TUNED"])
    parser.add_argument("--lambda-latency", type=float, default=0.0002)
    parser.add_argument("--lambda-payload", type=float, default=0.0000005)
    parser.add_argument("--precision-penalty-weight", type=float, default=0.0)
    parser.add_argument("--min-delta-precision", type=float, default=float("-inf"))
    parser.add_argument("--min-utility", type=float, default=0.0)
    parser.add_argument(
        "--action-min-delta-precision",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
        help="Per-action precision delta guard. Repeatable, e.g. B2_RECALL=-0.12.",
    )
    parser.add_argument(
        "--action-min-delta-recall",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
        help="Per-action recall delta guard. Repeatable.",
    )
    parser.add_argument(
        "--action-min-delta-small-recall",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
        help="Per-action small-recall delta guard. Repeatable.",
    )
    parser.add_argument(
        "--action-min-predicted-quality",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
        help="Per-action predicted quality guard. Repeatable.",
    )
    parser.add_argument(
        "--action-min-utility",
        action="append",
        default=[],
        metavar="ACTION=VALUE",
        help="Per-action post-cost utility guard. Repeatable.",
    )
    parser.add_argument(
        "--pair-mode",
        choices=["auto", "allowed_pairs", "all_directed"],
        default="all_directed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "communication_selector" / "matrix_20260429_b3_tuned",
    )
    parser.add_argument(
        "--monte-carlo-runs",
        type=int,
        default=0,
        help="Number of occupancy samples per fleet scenario. Uses each UAV's occupancy_probs.",
    )
    parser.add_argument("--seed", type=int, default=123, help="Random seed for Monte Carlo occupancy sampling.")
    return parser.parse_args()


def _parse_action_float_map(items: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected ACTION=VALUE guard spec, got: {item!r}")
        action_id, value = item.split("=", 1)
        action_id = action_id.strip()
        if not action_id:
            raise ValueError(f"Empty action id in guard spec: {item!r}")
        out[action_id] = float(value)
    return out


def _build_action_guards(args: argparse.Namespace) -> Dict[str, ActionGuard]:
    min_delta_precision = _parse_action_float_map(args.action_min_delta_precision)
    min_delta_recall = _parse_action_float_map(args.action_min_delta_recall)
    min_delta_small_recall = _parse_action_float_map(args.action_min_delta_small_recall)
    min_predicted_quality = _parse_action_float_map(args.action_min_predicted_quality)
    min_utility = _parse_action_float_map(args.action_min_utility)
    action_ids = set()
    for mapping in (
        min_delta_precision,
        min_delta_recall,
        min_delta_small_recall,
        min_predicted_quality,
        min_utility,
    ):
        action_ids.update(mapping)
    return {
        action_id: ActionGuard(
            min_delta_precision=min_delta_precision.get(action_id, -math.inf),
            min_delta_recall=min_delta_recall.get(action_id, -math.inf),
            min_delta_small_recall=min_delta_small_recall.get(action_id, -math.inf),
            min_predicted_delta_quality=min_predicted_quality.get(action_id, -math.inf),
            min_utility=min_utility.get(action_id, -math.inf),
        )
        for action_id in sorted(action_ids)
    }


def _guard_summary(action_guards: Dict[str, ActionGuard]) -> str:
    parts: List[str] = []
    for action_id, guard in sorted(action_guards.items()):
        fields = []
        for field_name in (
            "min_delta_precision",
            "min_delta_recall",
            "min_delta_small_recall",
            "min_predicted_delta_quality",
            "min_utility",
        ):
            value = getattr(guard, field_name)
            if math.isfinite(value):
                fields.append(f"{field_name}={value:g}")
        if fields:
            parts.append(f"{action_id}({','.join(fields)})")
    return "; ".join(parts)


def _infer_fieldnames(rows: Sequence[Dict[str, Any]]) -> List[str]:
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen.add(key)
            fieldnames.append(key)
    return fieldnames


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = _infer_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def _best_candidate(candidates: Sequence[PairCommunicationCandidate]) -> PairCommunicationCandidate | None:
    feasible = [item for item in candidates if item.feasible and math.isfinite(item.utility)]
    if not feasible:
        return None
    return max(
        feasible,
        key=lambda item: (
            item.utility,
            -item.pair_extra_latency_ms,
            item.front_uav_id,
            item.back_uav_id,
        ),
    )


def _selection_row(*, scenario_id: str, degradation: str, selection, candidates) -> Dict[str, Any]:
    best = _best_candidate(candidates)
    triggered = selection.selected_action_id != "none"
    row: Dict[str, Any] = {
        "scenario_id": scenario_id,
        "degradation_scenario": degradation,
        "selected_action_id": selection.selected_action_id,
        "selected_action_name": selection.selected_action_name,
        "trigger_collaboration": triggered,
        "selected_front_uav_id": selection.selected_front_uav_id,
        "selected_back_uav_id": selection.selected_back_uav_id,
        "selected_utility": selection.selected_utility,
        "candidate_count": len(candidates),
        "feasible_candidate_count": sum(1 for item in candidates if item.feasible),
    }
    if best is None:
        row.update(
            {
                "best_front_uav_id": "",
                "best_back_uav_id": "",
                "best_candidate_utility": "",
                "best_candidate_pair_extra_latency_ms": "",
                "best_candidate_tx_ms": "",
                "best_candidate_front_queue_ms": "",
                "best_candidate_back_queue_ms": "",
                "best_candidate_rate_mbps": "",
                "best_candidate_network_profile": "",
                "predicted_delta_quality": "",
                "extra_payload_bytes": "",
            }
        )
        return row
    row.update(
        {
            "best_front_uav_id": best.front_uav_id,
            "best_back_uav_id": best.back_uav_id,
            "best_candidate_utility": best.utility,
            "best_candidate_pair_extra_latency_ms": best.pair_extra_latency_ms,
            "best_candidate_tx_ms": best.front_to_back_tx_ms,
            "best_candidate_front_queue_ms": best.front_queue_delay_ms,
            "best_candidate_back_queue_ms": best.back_queue_delay_ms,
            "best_candidate_rate_mbps": best.front_to_back_rate_mbps,
            "best_candidate_network_profile": best.front_to_back_network_profile,
            "predicted_delta_quality": best.predicted_delta_quality,
            "extra_payload_bytes": best.extra_payload_bytes,
        }
    )
    return row


def _mean(values: Iterable[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan")
    return sum(clean) / len(clean)


def _summary_rows(selection_rows: Sequence[Dict[str, Any]], *, group_field: str) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in selection_rows:
        grouped[str(row[group_field])].append(row)
    out: List[Dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        trigger_count = sum(1 for row in rows if row["trigger_collaboration"])
        out.append(
            {
                group_field: key,
                "selection_count": len(rows),
                "trigger_count": trigger_count,
                "trigger_rate": trigger_count / len(rows) if rows else float("nan"),
                "mean_selected_utility": _mean(float(row["selected_utility"]) for row in rows),
                "mean_best_pair_latency_ms": _mean(
                    float(row["best_candidate_pair_extra_latency_ms"])
                    for row in rows
                    if row["best_candidate_pair_extra_latency_ms"] != ""
                ),
                "mean_best_tx_ms": _mean(
                    float(row["best_candidate_tx_ms"])
                    for row in rows
                    if row["best_candidate_tx_ms"] != ""
                ),
                "mean_best_back_queue_ms": _mean(
                    float(row["best_candidate_back_queue_ms"])
                    for row in rows
                    if row["best_candidate_back_queue_ms"] != ""
                ),
            }
        )
    return out


def _distribution_rows(selection_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts: Dict[tuple[str, str, str, str], int] = defaultdict(int)
    totals: Dict[tuple[str, str], int] = defaultdict(int)
    for row in selection_rows:
        scenario_id = str(row["scenario_id"])
        degradation = str(row["degradation_scenario"])
        back_id = str(row["selected_back_uav_id"])
        action_id = str(row["selected_action_id"])
        counts[(scenario_id, degradation, action_id, back_id)] += 1
        totals[(scenario_id, degradation)] += 1
    out = []
    for (scenario_id, degradation, action_id, back_id), count in sorted(counts.items()):
        total = totals[(scenario_id, degradation)]
        out.append(
            {
                "scenario_id": scenario_id,
                "degradation_scenario": degradation,
                "selected_action_id": action_id,
                "selected_back_uav_id": back_id,
                "count": count,
                "fraction": count / total if total else float("nan"),
            }
        )
    return out


def _action_distribution_rows(selection_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scopes = [
        ("overall", "all", lambda row: "all"),
        ("degradation", "degradation_scenario", lambda row: str(row["degradation_scenario"])),
        ("fleet", "scenario_id", lambda row: str(row["scenario_id"])),
    ]
    counts: Dict[tuple[str, str, str], int] = defaultdict(int)
    totals: Dict[tuple[str, str], int] = defaultdict(int)
    for row in selection_rows:
        action_id = str(row["selected_action_id"])
        for scope, _group_field, group_fn in scopes:
            group = group_fn(row)
            counts[(scope, group, action_id)] += 1
            totals[(scope, group)] += 1

    out = []
    for (scope, group, action_id), count in sorted(counts.items()):
        total = totals[(scope, group)]
        out.append(
            {
                "scope": scope,
                "group": group,
                "selected_action_id": action_id,
                "count": count,
                "fraction": count / total if total else float("nan"),
            }
        )
    return out


def _stringify_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [
        {key: _fmt(value) for key, value in row.items()}
        for row in rows
    ]


def _weighted_state_choice(uav, rng: random.Random) -> int:
    if not uav.occupancy_probs:
        return int(uav.occupancy_state)
    total = sum(uav.occupancy_probs.values())
    pick = rng.random() * total
    cumulative = 0.0
    for state, prob in sorted(uav.occupancy_probs.items()):
        cumulative += prob
        if pick <= cumulative:
            return int(state)
    return int(sorted(uav.occupancy_probs)[-1])


def _scenario_with_sampled_states(scenario, rng: random.Random):
    uavs = tuple(
        replace(uav, occupancy_state=_weighted_state_choice(uav, rng))
        for uav in scenario.uavs
    )
    return replace(scenario, uavs=uavs)


def _state_summary(scenario) -> str:
    return ";".join(f"{uav.uav_id}:{uav.occupancy_state}" for uav in scenario.uavs)


def _append_state_fields(row: Dict[str, Any], scenario) -> Dict[str, Any]:
    row["occupancy_states"] = _state_summary(scenario)
    for uav in scenario.uavs:
        row[f"state_{uav.uav_id}"] = int(uav.occupancy_state)
    return row


def _run_selection_for_scenario(
    *,
    scenario,
    degradation: str,
    performance_bank,
    communication_records,
    action_ids: Sequence[str],
    lambda_latency: float,
    lambda_payload: float,
    precision_penalty_weight: float,
    min_delta_precision: float,
    min_utility: float,
    action_guards: Dict[str, ActionGuard],
    pair_mode: str,
) -> tuple[List[PairCommunicationCandidate], Any, Dict[str, Any]]:
    candidates: List[PairCommunicationCandidate] = []
    for action_id in action_ids:
        candidates.extend(
            evaluate_pair_communication_candidates(
                scenario=scenario,
                performance_bank=performance_bank,
                communication_records=communication_records,
                degradation_scenario=degradation,
                action_id=action_id,
                lambda_latency=lambda_latency,
                lambda_payload=lambda_payload,
                precision_penalty_weight=precision_penalty_weight,
                min_delta_precision=min_delta_precision,
                min_utility=min_utility,
                action_guards=action_guards,
                pair_mode=pair_mode,
            )
        )
    selection = select_pair_communication_action(
        scenario_id=scenario.scenario_id,
        degradation_scenario=degradation,
        candidates=candidates,
        min_utility=min_utility,
    )
    row = _selection_row(
        scenario_id=scenario.scenario_id,
        degradation=degradation,
        selection=selection,
        candidates=candidates,
    )
    return candidates, selection, row


def _run_monte_carlo(
    *,
    scenario_paths: Sequence[Path],
    degradations: Sequence[str],
    performance_bank,
    communication_records,
    action_ids: Sequence[str],
    lambda_latency: float,
    lambda_payload: float,
    precision_penalty_weight: float,
    min_delta_precision: float,
    min_utility: float,
    action_guards: Dict[str, ActionGuard],
    pair_mode: str,
    runs: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for scenario_path in scenario_paths:
        base_scenario = load_scenario(scenario_path.expanduser().resolve())
        for run_idx in range(runs):
            sampled_scenario = _scenario_with_sampled_states(base_scenario, rng)
            for degradation in degradations:
                _candidates, _selection, row = _run_selection_for_scenario(
                    scenario=sampled_scenario,
                    degradation=degradation,
                    performance_bank=performance_bank,
                    communication_records=communication_records,
                    action_ids=action_ids,
                    lambda_latency=lambda_latency,
                    lambda_payload=lambda_payload,
                    precision_penalty_weight=precision_penalty_weight,
                    min_delta_precision=min_delta_precision,
                    min_utility=min_utility,
                    action_guards=action_guards,
                    pair_mode=pair_mode,
                )
                row["run_idx"] = run_idx
                _append_state_fields(row, sampled_scenario)
                rows.append(row)
    return rows


def main() -> None:
    args = _parse_args()
    action_guards = _build_action_guards(args)
    performance_bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    communication_records = []
    for bank_csv in args.communication_bank_csv:
        communication_records.extend(load_communication_cost_quality_bank(bank_csv.expanduser().resolve()))

    candidate_rows: List[Dict[str, str]] = []
    selection_rows: List[Dict[str, Any]] = []
    for scenario_path in args.scenario:
        scenario = load_scenario(scenario_path.expanduser().resolve())
        for degradation in args.degradation_scenario:
            candidates, selection, row = _run_selection_for_scenario(
                scenario=scenario,
                degradation=degradation,
                performance_bank=performance_bank,
                communication_records=communication_records,
                action_ids=args.action_id,
                lambda_latency=args.lambda_latency,
                lambda_payload=args.lambda_payload,
                precision_penalty_weight=args.precision_penalty_weight,
                min_delta_precision=args.min_delta_precision,
                min_utility=args.min_utility,
                action_guards=action_guards,
                pair_mode=args.pair_mode,
            )
            for candidate in candidates:
                candidate_row = pair_candidate_to_dict(candidate)
                candidate_row["matrix_selected_action_id"] = selection.selected_action_id
                candidate_row["matrix_selected_front_uav_id"] = selection.selected_front_uav_id
                candidate_row["matrix_selected_back_uav_id"] = selection.selected_back_uav_id
                candidate_rows.append(candidate_row)
            selection_rows.append(row)

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_csv = out_dir / "matrix_pair_candidates.csv"
    selection_csv = out_dir / "matrix_selection_summary.csv"
    by_degradation_csv = out_dir / "trigger_summary_by_degradation.csv"
    by_fleet_csv = out_dir / "trigger_summary_by_fleet.csv"
    back_dist_csv = out_dir / "selected_back_distribution.csv"
    action_dist_csv = out_dir / "selected_action_distribution.csv"
    _write_csv(candidate_csv, candidate_rows)
    _write_csv(selection_csv, _stringify_rows(selection_rows))
    _write_csv(by_degradation_csv, _stringify_rows(_summary_rows(selection_rows, group_field="degradation_scenario")))
    _write_csv(by_fleet_csv, _stringify_rows(_summary_rows(selection_rows, group_field="scenario_id")))
    _write_csv(back_dist_csv, _stringify_rows(_distribution_rows(selection_rows)))
    _write_csv(action_dist_csv, _stringify_rows(_action_distribution_rows(selection_rows)))

    mc_rows: List[Dict[str, Any]] = []
    if args.monte_carlo_runs > 0:
        mc_rows = _run_monte_carlo(
            scenario_paths=args.scenario,
            degradations=args.degradation_scenario,
            performance_bank=performance_bank,
            communication_records=communication_records,
            action_ids=args.action_id,
            lambda_latency=args.lambda_latency,
            lambda_payload=args.lambda_payload,
            precision_penalty_weight=args.precision_penalty_weight,
            min_delta_precision=args.min_delta_precision,
            min_utility=args.min_utility,
            action_guards=action_guards,
            pair_mode=args.pair_mode,
            runs=args.monte_carlo_runs,
            seed=args.seed,
        )
        _write_csv(out_dir / "monte_carlo_samples.csv", _stringify_rows(mc_rows))
        _write_csv(
            out_dir / "monte_carlo_trigger_summary_by_degradation.csv",
            _stringify_rows(_summary_rows(mc_rows, group_field="degradation_scenario")),
        )
        _write_csv(
            out_dir / "monte_carlo_trigger_summary_by_fleet.csv",
            _stringify_rows(_summary_rows(mc_rows, group_field="scenario_id")),
        )
        _write_csv(
            out_dir / "monte_carlo_selected_back_distribution.csv",
            _stringify_rows(_distribution_rows(mc_rows)),
        )
        _write_csv(
            out_dir / "monte_carlo_selected_action_distribution.csv",
            _stringify_rows(_action_distribution_rows(mc_rows)),
        )

    trigger_count = sum(1 for row in selection_rows if row["trigger_collaboration"])
    print("=" * 96)
    print(f"fleet_scenarios={len(args.scenario)} | degradation_scenarios={len(args.degradation_scenario)}")
    print(f"action_ids={','.join(args.action_id)} | precision_penalty_weight={args.precision_penalty_weight}")
    if action_guards:
        print(f"action_guards={_guard_summary(action_guards)}")
    print(f"selection_rows={len(selection_rows)} | candidate_rows={len(candidate_rows)}")
    print(f"trigger_count={trigger_count}/{len(selection_rows)}")
    print("-" * 96)
    print(f"matrix_pair_candidates: {candidate_csv}")
    print(f"matrix_selection_summary: {selection_csv}")
    print(f"trigger_summary_by_degradation: {by_degradation_csv}")
    print(f"trigger_summary_by_fleet: {by_fleet_csv}")
    print(f"selected_back_distribution: {back_dist_csv}")
    print(f"selected_action_distribution: {action_dist_csv}")
    if args.monte_carlo_runs > 0:
        mc_trigger_count = sum(1 for row in mc_rows if row["trigger_collaboration"])
        print("-" * 96)
        print(f"monte_carlo_runs={args.monte_carlo_runs} | seed={args.seed}")
        print(f"monte_carlo_samples={len(mc_rows)} | trigger_count={mc_trigger_count}/{len(mc_rows)}")
        print(f"monte_carlo_samples_csv: {out_dir / 'monte_carlo_samples.csv'}")
        print(f"monte_carlo_trigger_summary_by_degradation: {out_dir / 'monte_carlo_trigger_summary_by_degradation.csv'}")
        print(f"monte_carlo_trigger_summary_by_fleet: {out_dir / 'monte_carlo_trigger_summary_by_fleet.csv'}")
        print(f"monte_carlo_selected_back_distribution: {out_dir / 'monte_carlo_selected_back_distribution.csv'}")
        print(f"monte_carlo_selected_action_distribution: {out_dir / 'monte_carlo_selected_action_distribution.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
