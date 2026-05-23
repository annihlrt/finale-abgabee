from __future__ import annotations
from typing import Iterable, Tuple, Dict, List
import networkx as nx

Edge = Tuple[int, int]
OD = Tuple[int, int, float]

def apply_design_inplace(G: nx.DiGraph, upgraded_edges: Iterable[Edge], factor: float = 0.8) -> None:
    for u, v in G.edges():
        base = G[u][v]["base_cost"]
        G[u][v]["cost"] = float(base)

    for (u, v) in upgraded_edges:
        if G.has_edge(u, v):
            G[u][v]["cost"] *= factor

def compute_total_cost(G: nx.DiGraph, flows: Dict[Edge, float], cost_attr: str = "cost") -> float:
    return sum(f * G[u][v][cost_attr] for (u, v), f in flows.items() if G.has_edge(u, v))


from typing import Dict, List
from src.network.types import NetworkData, ODPair, SegmentKey
from src.lower_level.assignment import solve_lower_level_shortest_paths


def evaluate_design(net: NetworkData, od_list: List[ODPair], z: Dict[SegmentKey, int]) -> float:
    res = solve_lower_level_shortest_paths(net, od_list, z)
    return float(res["objective"])

