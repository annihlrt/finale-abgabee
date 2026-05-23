
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bilevel.problem import BilevelBikeNetworkProblem, BilevelParams
from src.bilevel.solvers import solve_greedy, solve_local_search_1opt
from src.network.synthetic import make_grid_arterial_city
from src.network.types import ODPair, SegmentKey

import random



BASELINE = dict(
    n_rows=10,
    n_cols=10,
    spacing=100.0,
    arterial_every=3,
    seed=7,
    local_penalty=0.2,
    arterial_penalty=1.2,
    arterial_upgrade_delta=1.0,
    arterial_upgrade_cost=50_000.0,
    existing_bike_lane_share=0.20,
    alpha=1.0,
    beta=1.0,
)


FIXED_BUDGET = 2_400_000.0

# OD generation parameters 
N_OD_PAIRS = 60
OD_DEMAND_MIN = 5.0
OD_DEMAND_MAX = 30.0
OD_SEED = 7

# Local-search iterations 
LOCAL_SEARCH_ITERS = 100


PARAM_SWEEPS: List[Tuple[str, str, List[Any]]] = [
   
    ("alpha",                  "bilevel",  [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    ("beta",                   "bilevel",  [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    ("arterial_penalty",       "network",  [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]),
    ("arterial_upgrade_delta", "network",  [0.2, 0.5, 0.8, 1.0, 1.2]),
    ("arterial_upgrade_cost",  "network",  [10_000, 25_000, 50_000, 75_000, 100_000]),
    ("existing_bike_lane_share", "network",[0.0, 0.10, 0.20, 0.30, 0.40, 0.50]),
    ("local_penalty",          "network",  [0.0, 0.1, 0.2, 0.4, 0.6]),
]



def make_od(n_rows: int, n_cols: int, n_pairs: int, seed: int) -> List[ODPair]:
    rng = random.Random(seed)

    def nid(r: int, c: int) -> int:
        return r * n_cols + c

    outer, inner = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            is_border = r == 0 or c == 0 or r == n_rows - 1 or c == n_cols - 1
            is_inner = 1 <= r <= n_rows - 2 and 1 <= c <= n_cols - 2
            if is_border:
                outer.append(nid(r, c))
            if is_inner:
                inner.append(nid(r, c))

    od_list: List[ODPair] = []
    seen: set = set()
    attempts = 0
    while len(od_list) < n_pairs and attempts < n_pairs * 50:
        attempts += 1
        if rng.random() < 0.7:
            o, d = rng.choice(outer), rng.choice(inner)
        else:
            o, d = rng.choice(inner), rng.choice(outer)
        if o == d or (o, d) in seen:
            continue
        seen.add((o, d))
        q = rng.uniform(OD_DEMAND_MIN, OD_DEMAND_MAX)
        od_list.append(ODPair(origin=o, destination=d, demand=q))
    return od_list


def seg_to_list(seg: SegmentKey) -> List[int]:
    return sorted(list(seg))


def build_problem(cfg: Dict[str, Any], budget: float) -> BilevelBikeNetworkProblem:
    net = make_grid_arterial_city(
        n_rows=cfg["n_rows"],
        n_cols=cfg["n_cols"],
        spacing=cfg["spacing"],
        arterial_every=cfg["arterial_every"],
        seed=cfg["seed"],
        local_penalty=cfg["local_penalty"],
        arterial_penalty=cfg["arterial_penalty"],
        arterial_upgrade_delta=cfg["arterial_upgrade_delta"],
        arterial_upgrade_cost=cfg["arterial_upgrade_cost"],
        existing_bike_lane_share=cfg["existing_bike_lane_share"],
    )
    od_list = make_od(cfg["n_rows"], cfg["n_cols"], N_OD_PAIRS, OD_SEED)
    params = BilevelParams(alpha=cfg["alpha"], beta=cfg["beta"])
    return BilevelBikeNetworkProblem(net=net, od_list=od_list, budget=budget, params=params)


def run_solvers(problem: BilevelBikeNetworkProblem) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}

    t0 = time.time()
    greedy_res = solve_greedy(problem)
    results["greedy"] = {
        "baseline_objective": float(greedy_res.baseline_objective),
        "final_objective": float(greedy_res.final_objective),
        "improvement": float(greedy_res.improvement),
        "improvement_pct": (
            100.0 * greedy_res.improvement / greedy_res.baseline_objective
            if greedy_res.baseline_objective > 0 else 0.0
        ),
        "used_budget": float(greedy_res.used_budget),
        "n_upgrades": len(greedy_res.chosen_upgrades),
        "runtime_sec": float(greedy_res.runtime_sec),
    }

    ls_res = solve_local_search_1opt(problem, start_z=greedy_res.z, max_iters=LOCAL_SEARCH_ITERS)
    results["local_search"] = {
        "baseline_objective": float(ls_res.baseline_objective),
        "final_objective": float(ls_res.final_objective),
        "improvement": float(ls_res.improvement),
        "improvement_pct": (
            100.0 * ls_res.improvement / ls_res.baseline_objective
            if ls_res.baseline_objective > 0 else 0.0
        ),
        "used_budget": float(ls_res.used_budget),
        "n_upgrades": len(ls_res.chosen_upgrades),
        "runtime_sec": float(ls_res.runtime_sec),
    }

    return results



METRICS = [
    ("improvement_pct", "Improvement [%]"),
    ("final_objective", "Final Objective"),
    ("n_upgrades", "Number of Upgrades"),
]


def plot_param_sweep(
    param_name: str,
    values: List[Any],
    solver_series: Dict[str, Dict[str, List[float]]],  # solver -> metric -> list of floats
    baseline_value: Any,
    fig_dir: str,
) -> None:
    for metric_key, metric_label in METRICS:
        fig, ax = plt.subplots(figsize=(7, 4))
        for solver_name, metric_dict in solver_series.items():
            ys = metric_dict.get(metric_key, [])
            ax.plot(values, ys, marker="o", label=solver_name)

        # Mark baseline value
        if baseline_value in values:
            ax.axvline(x=baseline_value, color="gray", linestyle="--", linewidth=0.8, label="baseline")

        ax.set_xlabel(param_name)
        ax.set_ylabel(metric_label)
        ax.set_title(f"Sensitivity: {param_name} → {metric_label}")
        ax.legend()
        plt.tight_layout()
        fname = os.path.join(fig_dir, f"{param_name}__{metric_key}.png")
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()



def main() -> None:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", "runs", f"sensitivity_{ts}")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print(f"Sensitivity analysis run: {run_dir}")
    print(f"Fixed budget: {FIXED_BUDGET:,.0f} EUR | grid: {BASELINE['n_rows']}x{BASELINE['n_cols']}\n")

    all_results: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for param_name, param_group, values in PARAM_SWEEPS:
        print(f"  Sweeping '{param_name}' over {values}")
        baseline_value = BASELINE[param_name]

        solver_series: Dict[str, Dict[str, List[float]]] = {
            "greedy": {m: [] for m, _ in METRICS},
            "local_search": {m: [] for m, _ in METRICS},
        }

        for val in values:
            cfg = dict(BASELINE)
            cfg[param_name] = val

            # Clamp upgrade_delta to not exceed arterial_penalty (avoids negative costs)
            if cfg["arterial_upgrade_delta"] > cfg["arterial_penalty"]:
                cfg["arterial_upgrade_delta"] = cfg["arterial_penalty"]

            try:
                problem = build_problem(cfg, FIXED_BUDGET)
                solver_results = run_solvers(problem)
            except Exception as exc:
                print(f"    ERROR at {param_name}={val}: {exc}")
                solver_results = {
                    "greedy": {m: float("nan") for m, _ in METRICS},
                    "local_search": {m: float("nan") for m, _ in METRICS},
                }

            entry: Dict[str, Any] = {
                "param": param_name,
                "param_group": param_group,
                "value": val,
                "budget": FIXED_BUDGET,
                "solvers": solver_results,
            }
            all_results.append(entry)

            for solver_name, res in solver_results.items():
                for metric_key, _ in METRICS:
                    solver_series[solver_name][metric_key].append(res.get(metric_key, float("nan")))

                summary_rows.append({
                    "param": param_name,
                    "param_group": param_group,
                    "value": val,
                    "is_baseline": val == baseline_value,
                    "budget": FIXED_BUDGET,
                    "solver": solver_name,
                    "baseline_objective": res.get("baseline_objective", float("nan")),
                    "final_objective": res.get("final_objective", float("nan")),
                    "improvement": res.get("improvement", float("nan")),
                    "improvement_pct": res.get("improvement_pct", float("nan")),
                    "used_budget": res.get("used_budget", float("nan")),
                    "n_upgrades": res.get("n_upgrades", float("nan")),
                    "runtime_sec": res.get("runtime_sec", float("nan")),
                })

            g = solver_results["greedy"]
            ls = solver_results["local_search"]
            print(
                f"    {param_name}={val!r:>8} | "
                f"greedy: {g.get('improvement_pct', float('nan')):.1f}% ({g.get('n_upgrades', '?')} ups) | "
                f"ls: {ls.get('improvement_pct', float('nan')):.1f}% ({ls.get('n_upgrades', '?')} ups)"
            )

        plot_param_sweep(param_name, values, solver_series, baseline_value, fig_dir)
        print()

    #  Save full results
    with open(os.path.join(run_dir, "sensitivity_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Save summary CSV 
    csv_path = os.path.join(run_dir, "sensitivity_summary.csv")
    fieldnames = [
        "param", "param_group", "value", "is_baseline", "budget",
        "solver", "baseline_objective", "final_objective",
        "improvement", "improvement_pct", "used_budget", "n_upgrades", "runtime_sec",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    _plot_tornado(summary_rows, run_dir)

    print(f"[OK] Saved to: {run_dir}")
    print(f"[OK] Summary CSV: {csv_path}")


def _plot_tornado(summary_rows: List[Dict[str, Any]], run_dir: str) -> None:
    """Bar chart showing the full range (max-min) of improvement_pct per parameter."""
    from collections import defaultdict

    ranges: Dict[str, float] = {}
    for param_name, _, _ in PARAM_SWEEPS:
        vals = [
            r["improvement_pct"]
            for r in summary_rows
            if r["param"] == param_name
            and r["solver"] == "greedy"
            and r["improvement_pct"] == r["improvement_pct"]  
        ]
        if len(vals) >= 2:
            ranges[param_name] = max(vals) - min(vals)

    if not ranges:
        return

    params_sorted = sorted(ranges, key=ranges.get)  
    rng_values = [ranges[p] for p in params_sorted]

    fig, ax = plt.subplots(figsize=(8, max(4, len(params_sorted) * 0.6)))
    bars = ax.barh(params_sorted, rng_values, color="steelblue")
    ax.set_xlabel("Range of Improvement [%]  (max − min across sweep)")
    ax.set_title("Sensitivity Tornado – Greedy Solver")
    ax.bar_label(bars, fmt="%.1f", padding=3)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "figures", "tornado_chart.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
