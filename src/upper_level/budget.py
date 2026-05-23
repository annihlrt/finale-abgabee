from __future__ import annotations
from typing import Dict, Tuple, List
import networkx as nx

Edge = Tuple[int, int]

def default_upgrade_costs(G: nx.DiGraph, multiplier: float = 10.0) -> Dict[Edge, float]:
    costs = {}
    for u, v in G.edges():
        base = float(G[u][v]["base_cost"])
        costs[(u, v)] = multiplier * base
    return costs

def total_upgrade_cost(upgrades: List[Edge], upgrade_cost: Dict[Edge, float]) -> float:
    return sum(upgrade_cost[e] for e in upgrades)
