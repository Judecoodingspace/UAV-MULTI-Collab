#!/usr/bin/env python3
"""
Run a joint UAV-and-action selection scenario on top of measured phase-2 data.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from swarm_selection import evaluate_scenario, load_performance_bank, load_scenario
from swarm_selection.selector import candidate_to_dict


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a fleet scenario over the measured performance bank.")
    parser.add_argument("--scenario", type=Path, required=True, help="Fleet scenario JSON path.")
    parser.add_argument("--performance-bank-csv", type=Path, required=True, help="Performance bank CSV path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "swarm_selection",
        help="Directory to save scenario outputs.",
    )
    parser.add_argument(
        "--occupancy-state-scan",
        action="store_true",
        help="Evaluate every 0/1/2 occupancy-state combination and save occupancy_state_scan.csv.",
    )
    parser.add_argument(
        "--monte-carlo-runs",
        type=int,
        default=0,
        help="Number of probabilistic occupancy samples to run. Uses each UAV's occupancy_probs when present.",
    )
    parser.add_argument("--seed", type=int, default=123, help="Random seed for Monte Carlo occupancy sampling.")
    return parser.parse_args()


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_float(value: float) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.6f}"


def _energy_pareto_front(candidates, *, energy_attr: str) -> List[Any]:
    feasible = [
        candidate for candidate in candidates
        if candidate.feasible
        and math.isfinite(candidate.system_latency_ms)
        and math.isfinite(candidate.gt_f1)
        and math.isfinite(getattr(candidate, energy_attr))
    ]
    frontier = []
    for candidate in feasible:
        latency = candidate.system_latency_ms
        f1 = candidate.gt_f1
        energy = getattr(candidate, energy_attr)
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            other_latency = other.system_latency_ms
            other_f1 = other.gt_f1
            other_energy = getattr(other, energy_attr)
            if (
                other_latency <= latency
                and other_f1 >= f1
                and other_energy <= energy
                and (
                    other_latency < latency
                    or other_f1 > f1
                    or other_energy < energy
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return sorted(
        frontier,
        key=lambda candidate: (
            candidate.system_latency_ms,
            getattr(candidate, energy_attr),
            -candidate.gt_f1,
            candidate.execution_mode,
            candidate.action_id,
            candidate.uav_id,
            candidate.back_uav_id,
        ),
    )


def _write_energy_pareto_outputs(*, result, out_dir: Path) -> Dict[str, Path]:
    outputs = {
        "front_energy": out_dir / "energy_pareto_front_energy.csv",
        "total_energy": out_dir / "energy_pareto_total_energy.csv",
    }
    for label, energy_attr in (
        ("front_energy", "front_energy_j"),
        ("total_energy", "total_energy_j"),
    ):
        rows = []
        for candidate in _energy_pareto_front(result.candidates, energy_attr=energy_attr):
            row = candidate_to_dict(candidate)
            row["pareto_objective"] = f"system_latency_ms,gt_f1,{energy_attr}"
            rows.append(row)
        _write_csv(outputs[label], rows)
    return outputs


def _percentile(values: List[float], percentile: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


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


def _scenario_with_states(scenario, states: List[int]):
    uavs = tuple(
        replace(uav, occupancy_state=int(state))
        for uav, state in zip(scenario.uavs, states)
    )
    return replace(scenario, uavs=uavs)


def _state_summary(scenario) -> str:
    return ";".join(f"{uav.uav_id}:{uav.occupancy_state}" for uav in scenario.uavs)


def _winner_row(
    *,
    index_key: str,
    index_value: int,
    scenario,
    preference: str,
    candidate,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        index_key: index_value,
        "occupancy_states": _state_summary(scenario),
        "preference": preference,
    }
    for uav in scenario.uavs:
        row[f"state_{uav.uav_id}"] = int(uav.occupancy_state)

    if candidate is None:
        row.update(
            {
                "winner_uav_id": "none",
                "front_uav_id": "none",
                "back_uav_id": "none",
                "execution_mode": "none",
                "action_id": "none",
                "action_name": "none",
                "network_profile": "",
                "front_to_back_network_profile": "",
                "system_latency_ms": "",
                "queue_delay_ms": "",
                "queue_delay_ratio": "",
                "gt_f1": "",
                "gt_ap50": "",
                "front_energy_j": "",
                "back_energy_j": "",
                "total_energy_j": "",
                "front_compute_occupancy_ms": "",
                "energy_scope": "",
            }
        )
        return row

    queue_ratio = (
        candidate.queue_delay_ms / candidate.system_latency_ms
        if math.isfinite(candidate.queue_delay_ms)
        and math.isfinite(candidate.system_latency_ms)
        and candidate.system_latency_ms > 0.0
        else float("nan")
    )
    row.update(
        {
            "winner_uav_id": candidate.uav_id,
            "front_uav_id": candidate.front_uav_id or candidate.uav_id,
            "back_uav_id": candidate.back_uav_id,
            "execution_mode": candidate.execution_mode,
            "action_id": candidate.action_id,
            "action_name": candidate.action_name,
            "network_profile": candidate.network_profile,
            "front_to_back_network_profile": candidate.front_to_back_network_profile,
            "system_latency_ms": _format_float(candidate.system_latency_ms),
            "queue_delay_ms": _format_float(candidate.queue_delay_ms),
            "queue_delay_ratio": _format_float(queue_ratio),
            "gt_f1": _format_float(candidate.gt_f1),
            "gt_ap50": _format_float(candidate.gt_ap50),
            "front_energy_j": _format_float(candidate.front_energy_j),
            "back_energy_j": _format_float(candidate.back_energy_j),
            "total_energy_j": _format_float(candidate.total_energy_j),
            "front_compute_occupancy_ms": _format_float(candidate.front_compute_occupancy_ms),
            "energy_scope": candidate.energy_scope,
        }
    )
    return row


def _write_occupancy_state_scan(*, scenario, bank, out_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for combo_idx, states in enumerate(itertools.product((0, 1, 2), repeat=len(scenario.uavs))):
        sampled_scenario = _scenario_with_states(scenario, list(states))
        result = evaluate_scenario(sampled_scenario, bank)
        feasible_count = sum(1 for candidate in result.candidates if candidate.feasible)
        for preference, candidate in result.winners.items():
            row = _winner_row(
                index_key="combo_idx",
                index_value=combo_idx,
                scenario=sampled_scenario,
                preference=preference,
                candidate=candidate,
            )
            row["feasible_candidates"] = feasible_count
            rows.append(row)
    _write_csv(out_dir / "occupancy_state_scan.csv", rows)


def _write_monte_carlo_outputs(*, scenario, bank, out_dir: Path, runs: int, seed: int) -> None:
    rng = random.Random(seed)
    sample_rows: List[Dict[str, Any]] = []
    winner_counts: Dict[tuple[str, str, str, str, str, str, str], int] = defaultdict(int)
    action_counts: Dict[tuple[str, str], int] = defaultdict(int)
    latency_values: Dict[str, List[float]] = defaultdict(list)

    for run_idx in range(runs):
        states = [_weighted_state_choice(uav, rng) for uav in scenario.uavs]
        sampled_scenario = _scenario_with_states(scenario, states)
        result = evaluate_scenario(sampled_scenario, bank)
        for preference, candidate in result.winners.items():
            row = _winner_row(
                index_key="run_idx",
                index_value=run_idx,
                scenario=sampled_scenario,
                preference=preference,
                candidate=candidate,
            )
            sample_rows.append(row)
            if candidate is None:
                winner_counts[(preference, "none", "none", "none", "none", "", "")] += 1
                action_counts[(preference, "none")] += 1
                continue
            winner_counts[
                (
                    preference,
                    candidate.front_uav_id or candidate.uav_id,
                    candidate.back_uav_id,
                    candidate.execution_mode,
                    candidate.action_id,
                    candidate.network_profile,
                    candidate.front_to_back_network_profile,
                )
            ] += 1
            action_counts[(preference, candidate.action_id)] += 1
            if math.isfinite(candidate.system_latency_ms):
                latency_values[preference].append(candidate.system_latency_ms)

    _write_csv(out_dir / "monte_carlo_samples.csv", sample_rows)

    winner_rows = [
        {
            "preference": preference,
            "winner_uav_id": front_uav_id,
            "front_uav_id": front_uav_id,
            "back_uav_id": back_uav_id,
            "execution_mode": execution_mode,
            "action_id": action_id,
            "network_profile": network_profile,
            "front_to_back_network_profile": front_to_back_network_profile,
            "count": count,
            "fraction": _format_float(count / runs if runs else float("nan")),
        }
        for (
            preference,
            front_uav_id,
            back_uav_id,
            execution_mode,
            action_id,
            network_profile,
            front_to_back_network_profile,
        ), count in sorted(winner_counts.items())
    ]
    _write_csv(out_dir / "winner_distribution.csv", winner_rows)

    action_rows = [
        {
            "preference": preference,
            "action_id": action_id,
            "count": count,
            "fraction": _format_float(count / runs if runs else float("nan")),
        }
        for (preference, action_id), count in sorted(action_counts.items())
    ]
    _write_csv(out_dir / "action_distribution.csv", action_rows)

    latency_rows = []
    for preference in sorted(latency_values):
        values = latency_values[preference]
        latency_rows.append(
            {
                "preference": preference,
                "count": len(values),
                "mean_ms": _format_float(sum(values) / len(values) if values else float("nan")),
                "p50_ms": _format_float(_percentile(values, 50.0)),
                "p95_ms": _format_float(_percentile(values, 95.0)),
                "min_ms": _format_float(min(values) if values else float("nan")),
                "max_ms": _format_float(max(values) if values else float("nan")),
            }
        )
    _write_csv(out_dir / "latency_summary.csv", latency_rows)


def main() -> None:
    args = _parse_args()
    scenario = load_scenario(args.scenario.expanduser().resolve())
    bank = load_performance_bank(args.performance_bank_csv.expanduser().resolve())
    result = evaluate_scenario(scenario, bank)

    out_dir = args.output_dir.expanduser().resolve() / scenario.scenario_id
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_csv = out_dir / "candidate_scores.csv"
    candidate_rows = [candidate_to_dict(candidate) for candidate in result.candidates]
    _write_csv(candidate_csv, candidate_rows)
    energy_pareto_paths = _write_energy_pareto_outputs(result=result, out_dir=out_dir)

    winners_json = out_dir / "selection_result.json"
    payload: Dict[str, Any] = {
        "scenario_id": result.scenario_id,
        "winners": {
            preference: (None if candidate is None else asdict(candidate))
            for preference, candidate in result.winners.items()
        },
    }
    winners_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.occupancy_state_scan:
        _write_occupancy_state_scan(scenario=scenario, bank=bank, out_dir=out_dir)
    if args.monte_carlo_runs > 0:
        _write_monte_carlo_outputs(
            scenario=scenario,
            bank=bank,
            out_dir=out_dir,
            runs=args.monte_carlo_runs,
            seed=args.seed,
        )

    print("=" * 96)
    print(f"scenario: {scenario.scenario_id}")
    for preference, candidate in result.winners.items():
        if candidate is None:
            print(f"{preference:>15}: none")
            continue
        print(
            f"{preference:>15}: front={candidate.front_uav_id or candidate.uav_id} "
            f"back={candidate.back_uav_id} mode={candidate.execution_mode} action={candidate.action_id} "
            f"lat={candidate.system_latency_ms:.2f}ms f1={candidate.gt_f1:.4f} "
            f"front_energy={candidate.front_energy_j:.3f}J total_energy={candidate.total_energy_j:.3f}J "
            f"net={candidate.network_profile}"
        )
    print("-" * 96)
    print(f"candidate_csv: {candidate_csv}")
    print(f"energy_pareto_front_energy: {energy_pareto_paths['front_energy']}")
    print(f"energy_pareto_total_energy: {energy_pareto_paths['total_energy']}")
    print(f"winners_json: {winners_json}")
    if args.occupancy_state_scan:
        print(f"state_scan_csv: {out_dir / 'occupancy_state_scan.csv'}")
    if args.monte_carlo_runs > 0:
        print(f"monte_carlo_samples: {out_dir / 'monte_carlo_samples.csv'}")
        print(f"winner_distribution: {out_dir / 'winner_distribution.csv'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
