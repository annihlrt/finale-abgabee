from __future__ import annotations
from typing import Dict, List, Tuple
import networkx as nx

from src.lower_level.assignment import all_or_nothing_assignment
from src.upper_level.evaluate import apply_design_inplace, compute_total_cost
from src.upper_level.budget import total_upgrade_cost

Edge = Tuple[int, int]
OD = Tuple[int, int, float]

def greedy_by_marginal_gain(
    G_base: nx.DiGraph,
    od: List[OD],
    candidate_edges: List[Edge],
    upgrade_cost: Dict[Edge, float],
    budget: float,
    factor: float = 0.8,
) -> List[Edge]:
    chosen: List[Edge] = []

    def eval_cost(upgrades: List[Edge]) -> float:
        G = G_base.copy()
        apply_design_inplace(G, upgrades, factor=factor)
        flows = all_or_nothing_assignment(G, od, edge_cost_attr="cost")
        return compute_total_cost(G, flows, cost_attr="cost")

    current_cost = eval_cost(chosen)

    remaining = set(candidate_edges)
    while True:
        best_edge = None
        best_new_cost = current_cost

        for e in list(remaining):
            cand = chosen + [e]
            if total_upgrade_cost(cand, upgrade_cost) <= budget + 1e-9:
                new_cost = eval_cost(cand)
                if new_cost < best_new_cost - 1e-9:
                    best_new_cost = new_cost
                    best_edge = e

        if best_edge is None:
            break

        chosen.append(best_edge)
        remaining.remove(best_edge)
        current_cost = best_new_cost

    return chosen
