from __future__ import annotations

import argparse
import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path

from src.io.load_data import load_wuerzburg_network, load_wuerzburg_od_pairs, seg_to_list
from src.io.upgraded_streets import export_upgraded_street_reports
from src.bilevel.problem import BilevelBikeNetworkProblem, BilevelParams
from src.bilevel.solvers import solve_greedy, solve_local_search_1opt
from src.upper_level.prefilter import (
    compute_segment_flows_baseline,
    rank_candidates_by_flow_per_cost,
    select_prefiltered_candidates,
)
from src.network.plotting import plot_network


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Würzburg bilevel case study with configurable AOI input files."
    )
    parser.add_argument(
        "--nodes-path",
        default="notebooks/data/processed/wue_innenstadt_nodes.csv",
        help="Path to nodes file (.csv or .gpkg with nodes layer).",
    )
    parser.add_argument(
        "--edges-path",
        default="notebooks/data/processed/wue_innenstadt_edges.csv",
        help="Path to edges file (.csv or .gpkg with edges layer).",
    )
    parser.add_argument(
        "--od-path",
        default="notebooks/data/processed/random_od_pairs.json",
        help="Path to OD pairs JSON.",
    )
    parser.add_argument(
        "--user-edges-gpkg-path",
        default="notebooks/data/processed/wue_user_edges.gpkg",
        help="Path to source user edges GeoPackage for upgraded street export.",
    )
    parser.add_argument(
        "--use-gpkg",
        action="store_true",
        help="Load nodes/edges from GeoPackage layers instead of CSV files.",
    )
    parser.add_argument(
        "--run-prefix",
        default="wue_casestudy",
        help="Run directory prefix under results/runs.",
    )
    parser.add_argument(
        "--area-label",
        default="Würzburg",
        help="Label used in logs/plots (e.g., Altstadt, Sanderau, Full City).",
    )
    parser.add_argument(
        "--n-od-pairs-limit",
        type=int,
        default=0,
        help="Maximum number of OD pairs used (0 = all).",
    )
    parser.add_argument(
        "--prefilter-top-k",
        type=int,
        default=200,
        help="Number of candidates kept after prefiltering (0 = keep all ranked candidates).",
    )
    parser.add_argument(
        "--prefilter-min-flow",
        type=float,
        default=1.0,
        help="Minimum baseline segment flow required to survive prefiltering.",
    )
    parser.add_argument(
        "--allow-local-upgrades",
        action="store_true",
        help="Allow local roads to be upgrade candidates instead of restricting upgrades to arterials.",
    )
    parser.add_argument(
        "--ls-max-iters",
        type=int,
        default=200,
        help="Maximum local-search iterations per budget.",
    )
    parser.add_argument(
        "--ls-max-swap-pairs",
        type=int,
        default=500,
        help="Max swap pairs evaluated per local-search iteration.",
    )
    parser.add_argument(
        "--budget-levels-eur",
        type=str,
        default="",
        help="Comma-separated explicit budget levels in EUR (e.g., 0,1000000,3000000). Overrides synthetic scaling when provided.",
    )
    parser.add_argument(
        "--max-budget-levels",
        type=int,
        default=0,
        help="Use only first N budget levels (0 = all).",
    )
    parser.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=120.0,
        help="Stop sweep after this many minutes.",
    )
    return parser.parse_args(argv)


def solution_to_json(res) -> Dict[str, Any]:
    """Convert solver result to JSON-serializable dict."""
    return {
        "baseline_objective": float(res.baseline_objective),
        "final_objective": float(res.final_objective),
        "improvement": float(res.improvement),
        "improvement_pct": 100.0 * float(res.improvement) / float(res.baseline_objective) if res.baseline_objective > 0 else 0.0,
        "used_budget": float(res.used_budget),
        "budget": float(res.budget),
        "n_upgrades": int(len(res.chosen_upgrades)),
        "chosen_upgrades": [seg_to_list(s) for s in res.chosen_upgrades],
        "runtime_sec": float(getattr(res, "runtime_sec", 0.0)),
    }


def _build_scaled_budgets_from_synthetic_intensity(
    total_upgradeable_budget_eur: float,
    synthetic_reference_budgets_eur: List[float],
    synthetic_reference_max_km: float,
    cost_per_km_upgrade_eur: float,
    round_to_eur: float,
) -> List[int]:
    synthetic_max_budget = synthetic_reference_max_km * cost_per_km_upgrade_eur
    if synthetic_max_budget <= 0:
        return [0]

    intensity_levels = [
        max(0.0, min(1.0, float(b) / synthetic_max_budget))
        for b in synthetic_reference_budgets_eur
    ]

    scaled_raw = [
        min(float(total_upgradeable_budget_eur), intensity * float(total_upgradeable_budget_eur))
        for intensity in intensity_levels
    ]

    scaled_rounded: List[int] = []
    for value in scaled_raw:
        rounded = value
        if round_to_eur > 0:
            rounded = round(value / round_to_eur) * round_to_eur
        rounded = int(round(min(rounded, float(total_upgradeable_budget_eur))))
        if not scaled_rounded or rounded > scaled_rounded[-1]:
            scaled_rounded.append(rounded)

    if not scaled_rounded or scaled_rounded[0] != 0:
        scaled_rounded = [0] + scaled_rounded

    return scaled_rounded


def _parse_manual_budget_levels_eur(raw_levels: str) -> List[int]:
    if not raw_levels or not raw_levels.strip():
        return []

    parsed: List[int] = []
    for token in raw_levels.split(","):
        value = token.strip()
        if not value:
            continue
        amount = int(round(float(value)))
        if amount < 0:
            raise ValueError(f"Budget levels must be non-negative, got: {amount}")
        parsed.append(amount)

    unique_sorted = sorted(set(parsed))
    if not unique_sorted:
        return []
    if unique_sorted[0] != 0:
        unique_sorted = [0] + unique_sorted
    return unique_sorted


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    print("\n" + "="*60)
    print(f"BILEVEL BIKE NETWORK OPTIMIZATION - {args.area_label.upper()} CASE STUDY")
    print("="*60 + "\n")
    
    # ========== PARAMETERS ==========
    
    # Data paths (relative to workspace root or notebook output)
    NODES_PATH = args.nodes_path
    EDGES_PATH = args.edges_path
    USER_EDGES_GPKG_PATH = args.user_edges_gpkg_path
    OD_PATH = args.od_path
    
    # Alternatively, use GeoPackage:
    # NODES_PATH = "notebooks/data/processed/wue_user_nodes.gpkg"
    # EDGES_PATH = "notebooks/data/processed/wue_user_edges.gpkg"
    # USE_GPKG = True
    USE_GPKG = args.use_gpkg
    
    # Economic assumptions aligned with synthetic experiments
    # 500,000 EUR per km => 50,000 EUR per 100m segment
    COST_PER_KM_UPGRADE = 500_000.0
    RESTRICT_UPGRADES_TO_ARTERIALS = not args.allow_local_upgrades
    
    # Highway filtering: disabled to maintain full network connectivity
    # Set to None to use all edges from the bike network
    EXCLUDE_HIGHWAY_TYPES = None

    # Synthetic reference for comparable investment intensity
    SYNTHETIC_REFERENCE_MAX_KM = 14.4
    SYNTHETIC_REFERENCE_BUDGETS_EUR = [0, 500_000, 1_500_000, 3_500_000, 6_000_000]
    BUDGET_ROUND_TO_EUR = 50_000.0
    
    # Bilevel parameters
    ALPHA = 1.0  # weight for distance/time
    BETA = 1.0   # weight for stress/penalty
    
    # OD demand parameters
    DEMAND_MIN = 5.0
    DEMAND_MAX = 30.0
    DEMAND_SEED = 42

    # Candidate prefiltering
    PREFILTER_ENABLED = True
    PREFILTER_TOP_K = max(0, int(args.prefilter_top_k))
    PREFILTER_MIN_FLOW = float(args.prefilter_min_flow)

    # Runtime limit
    MAX_RUNTIME_MINUTES = float(args.max_runtime_minutes)
    LS_MAX_ITERS = max(1, int(args.ls_max_iters))
    LS_MAX_SWAP_PAIRS = max(0, int(args.ls_max_swap_pairs))
    CASE_STUDY_NODE_SIZE = 6.0
    
    # ========== SETUP ==========
    
    # Create run directory
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", "runs", f"{args.run_prefix}_{ts}")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    
    print(f"Run directory: {run_dir}\n")
    
    # ========== LOAD DATA ==========
    
    print("Loading Würzburg network...")
    net = load_wuerzburg_network(
        nodes_path=NODES_PATH,
        edges_path=EDGES_PATH,
        use_gpkg=USE_GPKG,
        cost_per_km_upgrade=COST_PER_KM_UPGRADE,
        restrict_upgrades_to_arterials=RESTRICT_UPGRADES_TO_ARTERIALS,
        exclude_highway_types=EXCLUDE_HIGHWAY_TYPES,
    )
    print(f"  Nodes: {len(net.nodes)}")
    print(f"  Edges: {len(net.edges)}")

    # Count upgradeable segments + theoretical max investment volume
    upgradeable_segs = {
        attrs.segment_key
        for attrs in net.edges.values()
        if attrs.can_upgrade
    }

    upgradeable_edge_lengths_m = [
        float(attrs.length)
        for attrs in net.edges.values()
        if attrs.can_upgrade
    ]

    avg_upgradeable_edge_length_m = (
        float(sum(upgradeable_edge_lengths_m) / len(upgradeable_edge_lengths_m))
        if upgradeable_edge_lengths_m
        else 0.0
    )
    avg_upgradeable_edge_cost_eur = (avg_upgradeable_edge_length_m / 1000.0) * COST_PER_KM_UPGRADE

    segment_cost_map = {}
    for attrs in net.edges.values():
        if not attrs.can_upgrade:
            continue
        seg = attrs.segment_key
        segment_cost_map[seg] = max(segment_cost_map.get(seg, 0.0), float(attrs.upgrade_cost))

    total_upgradeable_budget = float(sum(segment_cost_map.values()))
    total_upgradeable_length_km = (
        total_upgradeable_budget / COST_PER_KM_UPGRADE if COST_PER_KM_UPGRADE > 0 else 0.0
    )

    manual_budget_levels_raw = (args.budget_levels_eur or "").strip()
    if manual_budget_levels_raw:
        BUDGETS = _parse_manual_budget_levels_eur(manual_budget_levels_raw)
        budget_definition_meta: Dict[str, Any] = {
            "method": "manual_cli",
            "budget_levels_eur_cli": manual_budget_levels_raw,
        }
    else:
        BUDGETS = _build_scaled_budgets_from_synthetic_intensity(
            total_upgradeable_budget_eur=total_upgradeable_budget,
            synthetic_reference_budgets_eur=SYNTHETIC_REFERENCE_BUDGETS_EUR,
            synthetic_reference_max_km=SYNTHETIC_REFERENCE_MAX_KM,
            cost_per_km_upgrade_eur=COST_PER_KM_UPGRADE,
            round_to_eur=BUDGET_ROUND_TO_EUR,
        )
        budget_definition_meta = {
            "method": "scaled_from_synthetic_intensity",
            "synthetic_reference_max_km": SYNTHETIC_REFERENCE_MAX_KM,
            "synthetic_reference_budgets_eur": SYNTHETIC_REFERENCE_BUDGETS_EUR,
            "round_to_eur": BUDGET_ROUND_TO_EUR,
        }

    print(f"  Upgradeable segments: {len(upgradeable_segs)}")
    print(f"  Upgradeable length (approx): {total_upgradeable_length_km:.2f} km")
    print(f"  Average upgradeable edge length: {avg_upgradeable_edge_length_m:.1f} m")
    print(f"  Average upgradeable edge cost: {avg_upgradeable_edge_cost_eur:,.0f} EUR")
    print(f"  Theoretical max investment volume: {total_upgradeable_budget:,.0f} EUR\n")

    print("  Budget levels (EUR -> approx km):")
    for budget in BUDGETS:
        print(f"    {budget:>10,} EUR -> {budget / COST_PER_KM_UPGRADE:>5.2f} km")
    MAX_BUDGET_LEVELS = int(args.max_budget_levels)
    if MAX_BUDGET_LEVELS > 0 and len(BUDGETS) > MAX_BUDGET_LEVELS:
        BUDGETS = BUDGETS[:MAX_BUDGET_LEVELS]
        print(f"  Using first {MAX_BUDGET_LEVELS} budget levels: {BUDGETS}")
    HIGHEST_BUDGET = max(BUDGETS) if BUDGETS else 0
    print()
    
    print("Loading OD pairs...")
    od_list = load_wuerzburg_od_pairs(
        od_path=OD_PATH,
        demand_min=DEMAND_MIN,
        demand_max=DEMAND_MAX,
        seed=DEMAND_SEED,
    )
    N_OD_PAIRS_LIMIT = int(args.n_od_pairs_limit)
    if N_OD_PAIRS_LIMIT > 0 and len(od_list) > N_OD_PAIRS_LIMIT:
        od_list = od_list[:N_OD_PAIRS_LIMIT]
        print(f"  OD pairs: {len(od_list)} (limited to {N_OD_PAIRS_LIMIT})")
    else:
        print(f"  OD pairs: {len(od_list)}")
    print()

    # ========== CANDIDATE PREFILTERING ==========

    prefiltered_candidates: List = []
    prefilter_meta: Dict[str, Any] = {
        "enabled": PREFILTER_ENABLED,
        "top_k": PREFILTER_TOP_K,
        "min_flow": PREFILTER_MIN_FLOW,
    }

    if PREFILTER_ENABLED:
        print(f"Running candidate prefiltering on {args.area_label} network...")
        prefilter_problem = BilevelBikeNetworkProblem(
            net=net,
            od_list=od_list,
            budget=HIGHEST_BUDGET,
            params=BilevelParams(alpha=ALPHA, beta=BETA),
        )

        segment_flows = compute_segment_flows_baseline(net, od_list)
        ranked = rank_candidates_by_flow_per_cost(
            problem=prefilter_problem,
            segment_flows=segment_flows,
            min_flow=PREFILTER_MIN_FLOW,
        )
        prefiltered_candidates = select_prefiltered_candidates(
            problem=prefilter_problem,
            segment_flows=segment_flows,
            top_k=PREFILTER_TOP_K,
            min_flow=PREFILTER_MIN_FLOW,
        )

        print(f"  Candidates before: {len(prefilter_problem.candidates)}")
        print(f"  Candidates after:  {len(prefiltered_candidates)}\n")

        prefilter_meta.update({
            "n_candidates_before": len(prefilter_problem.candidates),
            "n_candidates_after": len(prefiltered_candidates),
            "top_preview": [
                {
                    "segment": seg_to_list(seg),
                    "score": float(score),
                    "flow": float(flow),
                    "cost": float(cost),
                }
                for seg, score, flow, cost in ranked[:10]
            ],
        })
    else:
        prefilter_meta.update({
            "n_candidates_before": len(upgradeable_segs),
            "n_candidates_after": len(upgradeable_segs),
        })
    
    # ========== SAVE METADATA ==========
    
    meta = {
        "timestamp": ts,
        "network": {
            "n_nodes": len(net.nodes),
            "n_edges": len(net.edges),
            "n_upgradeable_segments": len(upgradeable_segs),
            "n_upgradeable_edges": len(upgradeable_edge_lengths_m),
            "total_upgradeable_length_km": float(total_upgradeable_length_km),
            "avg_upgradeable_edge_length_m": float(avg_upgradeable_edge_length_m),
            "avg_upgradeable_edge_cost_eur": float(avg_upgradeable_edge_cost_eur),
            "total_upgradeable_budget_eur": float(total_upgradeable_budget),
            "source": net.meta,
        },
        "economic": {
            "cost_per_km_upgrade_eur": COST_PER_KM_UPGRADE,
            "restrict_upgrades_to_arterials": RESTRICT_UPGRADES_TO_ARTERIALS,
        },
        "budget_definition": {
            **budget_definition_meta,
            "budgets_eur": BUDGETS,
            "budgets_km": [float(b / COST_PER_KM_UPGRADE) for b in BUDGETS],
        },
        "od": {
            "n_pairs": len(od_list),
            "demand_min": DEMAND_MIN,
            "demand_max": DEMAND_MAX,
            "seed": DEMAND_SEED,
        },
        "prefilter": prefilter_meta,
        "budgets": BUDGETS,
        "params": {"alpha": ALPHA, "beta": BETA},
        "runtime_limit": {
            "max_minutes": MAX_RUNTIME_MINUTES,
        },
    }
    
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    # Save OD list
    od_json = [
        {"origin": od.origin, "destination": od.destination, "demand": od.demand}
        for od in od_list
    ]
    with open(os.path.join(run_dir, "od_pairs.json"), "w", encoding="utf-8") as f:
        json.dump(od_json, f, indent=2)

    plot_network(
        net,
        z={},
        title=f"{args.area_label} - before upgrading | existing bike facilities",
        show=False,
        save_path=os.path.join(fig_dir, "network_before_upgrading.png"),
        highlight_existing_bike_facilities=True,
        node_size=CASE_STUDY_NODE_SIZE,
    )
    
    # ========== RUN BUDGET SWEEP ==========
    
    print("="*60)
    print("RUNNING BUDGET SWEEP")
    print("="*60 + "\n")
    
    sweep_results = []
    start_time = time.time()
    timeout_reached = False
    
    for budget in BUDGETS:
        # Check timeout
        elapsed_minutes = (time.time() - start_time) / 60.0
        if elapsed_minutes >= MAX_RUNTIME_MINUTES:
            print(f"\n*** TIMEOUT REACHED ({elapsed_minutes:.1f} min >= {MAX_RUNTIME_MINUTES:.1f} min) ***")
            print(f"*** Stopping after {len(sweep_results)} budget levels ***\n")
            timeout_reached = True
            break
        print(f"\n--- Budget: {budget} ---")
        
        # Create problem instance
        problem = BilevelBikeNetworkProblem(
            net=net,
            od_list=od_list,
            budget=budget,
            params=BilevelParams(alpha=ALPHA, beta=BETA),
        )

        if PREFILTER_ENABLED and prefiltered_candidates:
            problem.candidates = list(prefiltered_candidates)
        
        # Evaluate baseline
        baseline_eval = problem.evaluate({})
        baseline_obj = float(baseline_eval["objective"])
        print(f"  Baseline objective: {baseline_obj:.2f}")
        
        # Solver 1: Greedy
        print("  Running greedy solver...")
        res_greedy = solve_greedy(problem)
        print(f"    Objective: {res_greedy.final_objective:.2f} "
              f"(improvement: {res_greedy.improvement:.2f}, "
              f"{100*res_greedy.improvement/baseline_obj:.1f}%)")
        print(f"    Upgrades: {len(res_greedy.chosen_upgrades)}")
        print(f"    Budget used: {res_greedy.used_budget:.2f} / {budget}")
        print(f"    Runtime: {res_greedy.runtime_sec:.2f}s")
        
        # Solver 2: Local Search (starting from greedy)
        print("  Running local search (from greedy)...")
        res_ls = solve_local_search_1opt(
            problem,
            start_z=res_greedy.z,
            max_iters=LS_MAX_ITERS,
            max_swap_pairs=LS_MAX_SWAP_PAIRS,
        )
        print(f"    Objective: {res_ls.final_objective:.2f} "
              f"(improvement: {res_ls.improvement:.2f}, "
              f"{100*res_ls.improvement/baseline_obj:.1f}%)")
        print(f"    Upgrades: {len(res_ls.chosen_upgrades)}")
        print(f"    Budget used: {res_ls.used_budget:.2f} / {budget}")
        print(f"    Runtime: {res_ls.runtime_sec:.2f}s")
        
        # Store results
        sweep_results.append({
            "budget": budget,
            "baseline_objective": baseline_obj,
            "solvers": {
                "greedy": solution_to_json(res_greedy),
                "local_search": solution_to_json(res_ls),
            }
        })
        
        # Plot best solution for this budget
        z_dict = {seg: 1 for seg in res_ls.chosen_upgrades}
        if budget > 0 and len(res_ls.chosen_upgrades) > 0:
            plot_network(
                net,
                z=z_dict,
                    title=f"{args.area_label} - Budget {budget} - Local Search\n"
                      f"Improvement: {100*res_ls.improvement/baseline_obj:.1f}% "
                      f"({len(res_ls.chosen_upgrades)} segments)",
                show=False,
                save_path=os.path.join(fig_dir, f"network_budget_{budget}.png"),
                highlight_existing_bike_facilities=True,
                node_size=CASE_STUDY_NODE_SIZE,
            )

        if budget == HIGHEST_BUDGET:
            plot_network(
                net,
                z=z_dict,
                title=(
                    f"{args.area_label} - Highest Budget {budget} - Existing Facilities + Upgrades\n"
                    f"Improvement: {100*res_ls.improvement/baseline_obj:.1f}% "
                    f"({len(res_ls.chosen_upgrades)} segments)"
                ),
                show=False,
                save_path=os.path.join(
                    fig_dir,
                    f"network_budget_{budget}_existing_plus_upgrades.png",
                ),
                highlight_existing_bike_facilities=True,
                node_size=CASE_STUDY_NODE_SIZE,
            )
    
    # ========== SAVE RESULTS ==========
    
    with open(os.path.join(run_dir, "sweep_results.json"), "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2, ensure_ascii=False)
    
    # Save edges with upgrade info
    edges_out = []
    for (u, v), attrs in net.edges.items():
        edges_out.append({
            "u": int(u),
            "v": int(v),
            "segment": seg_to_list(attrs.segment_key),
            "length": float(attrs.length),
            "road_class": attrs.road_class,
            "base_penalty": float(attrs.base_penalty),
            "can_upgrade": bool(attrs.can_upgrade),
            "upgrade_cost": float(attrs.upgrade_cost),
            "upgrade_delta_penalty": float(attrs.upgrade_delta_penalty),
            "has_existing_bike_facility": bool(attrs.has_existing_bike_facility),
        })
    with open(os.path.join(run_dir, "edges.json"), "w", encoding="utf-8") as f:
        json.dump(edges_out, f, indent=2)
    
    # Save summary CSV (one row per budget x solver combo)
    import csv
    csv_path = os.path.join(run_dir, "summary.csv")
    fieldnames = [
        "budget", "solver",
        "baseline_objective", "final_objective", "improvement",
        "used_budget", "n_upgrades", "runtime_sec",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in sweep_results:
            B = entry["budget"]
            baseline = entry["baseline_objective"]
            for solver_name, sol in entry["solvers"].items():
                writer.writerow({
                    "budget": B,
                    "solver": solver_name,
                    "baseline_objective": baseline,
                    "final_objective": sol["final_objective"],
                    "improvement": sol["improvement"],
                    "used_budget": sol["used_budget"],
                    "n_upgrades": sol["n_upgrades"],
                    "runtime_sec": sol["runtime_sec"],
                })

    # Export upgraded street names + optional map layer
    upgraded_exports = export_upgraded_street_reports(
        run_dir=run_dir,
        source_edges_csv=EDGES_PATH,
        source_edges_gpkg=USER_EDGES_GPKG_PATH,
        source_edges_gpkg_layer="edges",
    )
    
    # Update metadata with final runtime info
    total_runtime_minutes = (time.time() - start_time) / 60.0
    meta["runtime_limit"].update({
        "timeout_reached": timeout_reached,
        "total_runtime_minutes": float(total_runtime_minutes),
        "budgets_completed": len(sweep_results),
        "budgets_total": len(BUDGETS),
    })
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    if timeout_reached:
        print("SWEEP STOPPED (TIMEOUT)")
    else:
        print("SWEEP COMPLETE")
    print("="*60)
    print(f"\nResults saved to: {run_dir}")
    print(f"  - meta.json")
    print(f"  - od_pairs.json")
    print(f"  - edges.json")
    print(f"  - sweep_results.json")
    print(f"  - summary.csv")
    print(f"  - upgraded_streets_detailed.csv")
    print(f"  - upgraded_streets_summary.csv")
    if upgraded_exports.get("summary_split_csv"):
        print(f"  - upgraded_streets_summary_split_by_facility.csv")
    if upgraded_exports.get("map_gpkg"):
        print(f"  - upgraded_edges_map.gpkg")
    print(f"  - figures/network_before_upgrading.png")
    print(f"  - figures/network_budget_*.png")
    print(f"  - figures/network_budget_{HIGHEST_BUDGET}_existing_plus_upgrades.png")
    
    # ========== SUMMARY TABLE ==========
    
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60 + "\n")
    
    print(f"{'Budget':<12} {'Solver':<15} {'Objective':<12} {'Improv %':<10} {'# Upgr':<8} {'Time (s)':<10}")
    print("-" * 77)
    
    for entry in sweep_results:
        B = entry["budget"]
        baseline = entry["baseline_objective"]
        
        for solver_name, sol in entry["solvers"].items():
            obj = sol["final_objective"]
            imp_pct = sol["improvement_pct"]
            n_upg = sol["n_upgrades"]
            runtime = sol["runtime_sec"]
            
            print(f"{B:<12} {solver_name:<15} {obj:<12.1f} {imp_pct:<10.1f} {n_upg:<8} {runtime:<10.2f}")
    
    print("\n" + "="*60)
    print("Next steps:")
    print("  1. Review the generated plots in figures/")
    print("  2. Run summarize_sweep.py to create summary CSV and budget curve")
    print(f"     Set RUN_DIR={run_dir}")
    print("  3. Adjust budgets and demand if needed")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
