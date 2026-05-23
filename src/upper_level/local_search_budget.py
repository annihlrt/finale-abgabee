from __future__ import annotations
from typing import List, Tuple, Dict, Optional
import random
import networkx as nx

from src.lower_level.assignment import all_or_nothing_assignment
from src.upper_level.evaluate import apply_design_inplace, compute_total_cost
from src.upper_level.budget import total_upgrade_cost

Edge = Tuple[int, int]
OD = Tuple[int, int, float]
#local search budget specifics
def local_search_budget(
    G_base: nx.DiGraph,
    od: List[OD],
    candidate_edges: List[Edge],
    upgrade_cost: Dict[Edge, float],
    budget: float,
    initial_upgrades: Optional[List[Edge]] = None,
    factor: float = 0.8,
    max_iters: int = 80,
    seed: int = 42,
    sample_neighbors: int = 60,
) -> Dict:
    rng = random.Random(seed)

    current = list(initial_upgrades) if initial_upgrades is not None else []
    # ensure feasibility
    current = [e for e in current if e in upgrade_cost]
    while total_upgrade_cost(current, upgrade_cost) > budget and len(current) > 0:
        current.pop()

    def feasible(upgrades: List[Edge]) -> bool:
        return total_upgrade_cost(upgrades, upgrade_cost) <= budget + 1e-9

    def evaluate(upgrades: List[Edge]):
        G = G_base.copy()
        apply_design_inplace(G, upgrades, factor=factor)
        flows = all_or_nothing_assignment(G, od, edge_cost_attr="cost")
        total = compute_total_cost(G, flows, cost_attr="cost")
        return total, flows

    best_cost, best_flows = evaluate(current)
    history = [{
        "iter": 0,
        "cost": best_cost,
        "upgrades": list(current),
        "upgrade_cost": total_upgrade_cost(current, upgrade_cost)
    }]

    for it in range(1, max_iters + 1):
        improved = False
        best_neighbor = None
        best_neighbor_cost = best_cost
        best_neighbor_flows = None

        current_set = set(current)
        pool_in = [e for e in candidate_edges if e not in current_set]
        rng.shuffle(pool_in)

        neighbors = []

        for e_in in pool_in[:sample_neighbors]:
            cand = current + [e_in]
            if feasible(cand):
                neighbors.append((cand, f"add {e_in}"))

        if len(current) > 0:
            pool_out = list(current)
            rng.shuffle(pool_out)
            for e_out in pool_out:
                base_list = [e for e in current if e != e_out]
                for e_in in pool_in[:sample_neighbors]:
                    cand = base_list + [e_in]
                    if len(set(cand)) == len(cand) and feasible(cand):
                        neighbors.append((cand, f"swap {e_out}->{e_in}"))
                if len(neighbors) >= sample_neighbors:
                    break

        for upgrades, move_desc in neighbors:
            cost, flows = evaluate(upgrades)
            if cost < best_neighbor_cost - 1e-9:
                best_neighbor_cost = cost
                best_neighbor = (upgrades, move_desc)
                best_neighbor_flows = flows

        if best_neighbor is not None:
            current = best_neighbor[0]
            best_cost = best_neighbor_cost
            best_flows = best_neighbor_flows
            improved = True

        history.append({
            "iter": it,
            "cost": best_cost,
            "upgrades": list(current),
            "upgrade_cost": total_upgrade_cost(current, upgrade_cost),
            "improved": improved,
            "neighbors_checked": len(neighbors),
        })

        if not improved:
            break

    return {
        "best_cost": best_cost,
        "best_upgrades": list(current),
        "best_upgrade_cost": total_upgrade_cost(current, upgrade_cost),
        "best_flows": best_flows,
        "history": history,
    }
