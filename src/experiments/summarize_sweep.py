from __future__ import annotations

import os
import json
import csv
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


def load_sweep(run_dir: str) -> List[Dict[str, Any]]:
    path = os.path.join(run_dir, "sweep_results.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find sweep_results.json in: {run_dir}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_summary_csv(run_dir: str, sweep: List[Dict[str, Any]]) -> str:
    out_path = os.path.join(run_dir, "summary.csv")

    rows: List[Dict[str, Any]] = []
    for entry in sweep:
        B = entry["budget"]
        baseline = entry.get("baseline_objective", None)
        solvers: Dict[str, Any] = entry.get("solvers", {})

        for solver_name, s in solvers.items():
            rows.append({
                "budget": B,
                "solver": solver_name,
                "baseline_objective": baseline,
                "final_objective": s.get("final_objective"),
                "improvement": s.get("improvement"),
                "used_budget": s.get("used_budget"),
                "n_upgrades": s.get("n_upgrades"),
                "runtime_sec": s.get("runtime_sec"),
            })

    fieldnames = [
        "budget", "solver",
        "baseline_objective", "final_objective", "improvement",
        "used_budget", "n_upgrades", "runtime_sec",
    ]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    return out_path


def plot_budget_curve(run_dir: str, sweep: List[Dict[str, Any]], solvers_to_plot: Optional[List[str]] = None) -> str:
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_path = os.path.join(fig_dir, "budget_curve.png")

    series: Dict[str, List[tuple[float, float]]] = {}

    for entry in sweep:
        B = float(entry["budget"])
        solvers: Dict[str, Any] = entry.get("solvers", {})
        for solver_name, s in solvers.items():
            if solvers_to_plot is not None and solver_name not in solvers_to_plot:
                continue
            series.setdefault(solver_name, []).append((B, float(s["final_objective"])))

    for solver_name in series:
        series[solver_name].sort(key=lambda x: x[0])

    plt.figure()
    for solver_name, pts in series.items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plt.plot(xs, ys, marker="o", label=solver_name)

    plt.xlabel("Budget")
    plt.ylabel("Objective (generalized cost)")
    plt.title("Objective vs Budget (Synthetic)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    return out_path


def main():
    run_dir = os.environ.get("RUN_DIR", "").strip()
    if not run_dir:
        raise RuntimeError(
            "Please set RUN_DIR to your run folder, e.g.\n"
            "  RUN_DIR=results/runs/bilevel_synth_20260223_123456 python -m src.experiments.summarize_sweep"
        )

    sweep = load_sweep(run_dir)

    csv_path = write_summary_csv(run_dir, sweep)
    fig_path = plot_budget_curve(run_dir, sweep, solvers_to_plot=None)

    print("[OK] Wrote:", csv_path)
    print("[OK] Saved:", fig_path)


if __name__ == "__main__":
    main()