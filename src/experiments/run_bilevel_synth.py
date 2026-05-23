from __future__ import annotations

from typing import List, Dict, Callable, Any
import os
import json
import csv
from datetime import datetime
import random

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, must be set before any other matplotlib import

from src.network.synthetic import make_grid_arterial_city
from src.network.types import ODPair, SegmentKey
from src.network.plotting import plot_network

from src.bilevel.problem import BilevelBikeNetworkProblem, BilevelParams
from src.bilevel.solvers import solve_greedy, solve_local_search_1opt


def make_synthetic_od(
    n_rows: int,
    n_cols: int,
    n_pairs: int = 60,
    demand_min: float = 5.0,
    demand_max: float = 30.0,
    seed: int = 42,
) -> List[ODPair]:
    rng = random.Random(seed)

    def nid(r: int, c: int) -> int:
        return r * n_cols + c

    outer, inner = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            is_border = (r == 0 or c == 0 or r == n_rows - 1 or c == n_cols - 1)
            is_inner = (1 <= r <= n_rows - 2) and (1 <= c <= n_cols - 2)
            if is_border:
                outer.append(nid(r, c))
            if is_inner:
                inner.append(nid(r, c))

    od_list: List[ODPair] = []
    for _ in range(n_pairs):
        if rng.random() < 0.5:
            o = rng.choice(outer)
            d = rng.choice(inner)
        else:
            o = rng.choice(inner)
            d = rng.choice(outer)
        if o == d:
            continue
        q = rng.uniform(demand_min, demand_max)
        od_list.append(ODPair(origin=o, destination=d, demand=q))
    return od_list


def seg_to_list(seg: SegmentKey) -> List[int]:
    return sorted(list(seg))


def solution_to_json(res) -> Dict[str, Any]:
    """Convert your solver result object into JSON-serializable dict (common schema)."""
    return {
        "final_objective": float(res.final_objective),
        "improvement": float(res.improvement),
        "used_budget": float(res.used_budget),
        "n_upgrades": int(len(res.chosen_upgrades)),
        "chosen_upgrades": [seg_to_list(s) for s in res.chosen_upgrades],
        "runtime_sec": float(getattr(res, "runtime_sec", 0.0)),
    }


def write_summary_csv(run_dir: str, sweep_results: List[Dict[str, Any]]) -> str:
    out_path = os.path.join(run_dir, "summary.csv")
    fieldnames = [
        "budget",
        "solver",
        "baseline_objective",
        "final_objective",
        "improvement",
        "improvement_pct",
        "used_budget",
        "n_upgrades",
        "runtime_sec",
    ]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for entry in sweep_results:
            budget = float(entry.get("budget", 0.0))
            baseline = float(entry.get("baseline_objective", 0.0))
            solvers = entry.get("solvers", {})

            for solver_name, s in solvers.items():
                improvement = float(s.get("improvement", 0.0))
                writer.writerow(
                    {
                        "budget": budget,
                        "solver": solver_name,
                        "baseline_objective": baseline,
                        "final_objective": float(s.get("final_objective", 0.0)),
                        "improvement": improvement,
                        "improvement_pct": (100.0 * improvement / baseline) if baseline > 0 else 0.0,
                        "used_budget": float(s.get("used_budget", 0.0)),
                        "n_upgrades": int(s.get("n_upgrades", 0)),
                        "runtime_sec": float(s.get("runtime_sec", 0.0)),
                    }
                )

    return out_path


def main():
    seed = 7
    n_rows, n_cols = 20, 10
    existing_bike_lane_share = 0.20  # random share of arterial segments with baseline bike lanes

    # Build network
    net = make_grid_arterial_city(
        n_rows=n_rows,
        n_cols=n_cols,
        spacing=100.0,
        arterial_every=3,
        seed=seed,
        local_penalty=0.2,
        arterial_penalty=1.2,
        arterial_upgrade_delta=1.0,
        # Align synthetic bilevel economics with run_synth.py
        arterial_upgrade_cost=50_000.0,
        existing_bike_lane_share=existing_bike_lane_share,
    )

    print(
        "Existing arterial bike-lane share (requested/realized): "
        f"{net.meta.get('existing_bike_lane_share_requested', 0.0):.2f}/"
        f"{net.meta.get('existing_bike_lane_share_realized', 0.0):.2f}"
    )
    od_list = make_synthetic_od(n_rows, n_cols, seed=seed)

    # Create run directory
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", "runs", f"bilevel_synth_{ts}")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Save meta + OD + edges once
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(net.meta, f, indent=2)

    with open(os.path.join(run_dir, "od.json"), "w", encoding="utf-8") as f:
        json.dump([od.__dict__ for od in od_list], f, indent=2)

    edges_out = []
    for (u, v), a in net.edges.items():
        edges_out.append({
            "u": u, "v": v,
            "segment": seg_to_list(a.segment_key),
            "length": a.length,
            "road_class": a.road_class,
            "base_penalty": a.base_penalty,
            "can_upgrade": a.can_upgrade,
            "upgrade_cost": a.upgrade_cost,
            "upgrade_delta_penalty": a.upgrade_delta_penalty,
            "has_existing_bike_lane": bool(a.road_class == "arterial" and not a.can_upgrade),
        })
    with open(os.path.join(run_dir, "edges.json"), "w", encoding="utf-8") as f:
        json.dump(edges_out, f, indent=2)

    # --- Solver registry (add/remove solvers here) ---
    # Each solver returns a result object with fields:
    # baseline_objective, final_objective, improvement, used_budget, chosen_upgrades, z, runtime_sec
    SolverFn = Callable[[BilevelBikeNetworkProblem, Dict[str, Any]], Any]

    def _greedy(problem: BilevelBikeNetworkProblem, ctx: Dict[str, Any]):
        return solve_greedy(problem)

    def _local_search(problem: BilevelBikeNetworkProblem, ctx: Dict[str, Any]):
        start = ctx["greedy"].z if "greedy" in ctx else {}
        return solve_local_search_1opt(problem, start_z=start, max_iters=200)

    solvers: Dict[str, SolverFn] = { # type: ignore
        "greedy": _greedy,
        "local_search_1opt": _local_search,
        # Later: "sa": _simulated_annealing, "vnd": _vnd, ...
    }

    # Budget sweep
    budgets = [0.0, 800_000.0, 2_400_000.0, 5_600_000.0, 9_600_000.0]
    plot_budget = 5_600_000.0  # only plot for one budget to avoid clutter

    sweep_results = []

    for B in budgets:
        problem = BilevelBikeNetworkProblem(
            net=net,
            od_list=od_list,
            budget=B,
            params=BilevelParams(alpha=1.0, beta=1.0),
        )

        # run solvers in order; store results in ctx so later solvers can use earlier ones
        ctx: Dict[str, Any] = {}
        per_solver_json: Dict[str, Any] = {}

        for name, fn in solvers.items():
            res = fn(problem, ctx)
            ctx[name] = res
            per_solver_json[name] = solution_to_json(res)

        # baseline objective: should be same across solvers; take from first solver run
        first_solver = next(iter(ctx.values()))
        baseline_obj = float(first_solver.baseline_objective)

        # plots for selected budget
        if abs(B - plot_budget) < 1e-9:
            plot_network(
                net, z={}, title=f"baseline (B={B:g})",
                show=False, save_path=os.path.join(fig_dir, "network_baseline.png")
            )
            plot_network(
                net,
                z={},
                title=f"before upgrading (B={B:g}) | existing bike lanes",
                show=False,
                save_path=os.path.join(fig_dir, "network_before_upgrading.png"),
                highlight_existing_bike_facilities=True,
            )
            for name, res in ctx.items():
                plot_network(
                    net, z=res.z, title=f"{name} (B={B:g})",
                    show=False, save_path=os.path.join(fig_dir, f"network_{name}.png")
                )
                plot_network(
                    net,
                    z=res.z,
                    title=f"{name} (B={B:g}) | existing bike lanes (green) + new upgrades (red)",
                    show=False,
                    save_path=os.path.join(fig_dir, f"network_{name}_bike_lanes_overlay.png"),
                    highlight_existing_bike_facilities=True,
                )

        sweep_results.append({
            "budget": float(B),
            "baseline_objective": baseline_obj,
            "solvers": per_solver_json,
        })

        # nice console line (compare solvers quickly)
        line = f"[B={B:>6.1f}] baseline={baseline_obj:.3f}"
        for name in solvers.keys():
            line += f" | {name}={ctx[name].final_objective:.3f}"
        print(line)

    with open(os.path.join(run_dir, "sweep_results.json"), "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)

    summary_csv = write_summary_csv(run_dir, sweep_results)

    print("Run saved to:", run_dir)
    print("Summary CSV:", summary_csv)


if __name__ == "__main__":
    main()