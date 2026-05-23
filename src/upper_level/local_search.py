from __future__ import annotations
from typing import List, Tuple, Dict, Iterable, Optional
import random
import networkx as nx

from src.lower_level.assignment import all_or_nothing_assignment
from src.upper_level.evaluate import apply_design_inplace, compute_total_cost

Edge = Tuple[int, int]
OD = Tuple[int, int, float]

#defining local search algorithm
def local_search_swaps(
    G_base: nx.DiGraph,
    od: List[OD],
    candidate_edges: List[Edge],
    initial_upgrades: Optional[List[Edge]] = None,
    max_upgrades: int = 1,
    factor: float = 0.8,
    max_iters: int = 50,
    seed: int = 42,
    sample_neighbors: int = 30,
) -> Dict:

    rng = random.Random(seed)

    # start solution
    current = list(initial_upgrades) if initial_upgrades is not None else []
    current = current[:max_upgrades]

    def evaluate(upgrades: List[Edge]) -> Tuple[float, Dict[Edge, float]]:
        G = G_base.copy()
        apply_design_inplace(G, upgrades, factor=factor)
        flows = all_or_nothing_assignment(G, od, edge_cost_attr="cost")
        total = compute_total_cost(G, flows, cost_attr="cost")
        return total, flows

    best_cost, best_flows = evaluate(current)
    history = [{"iter": 0, "cost": best_cost, "upgrades": list(current)}]

    for it in range(1, max_iters + 1):
        improved = False
        best_neighbor = None
        best_neighbor_cost = best_cost
        best_neighbor_flows = None

        current_set = set(current)

        if len(current) == 0:
            pool_in = [e for e in candidate_edges]
            rng.shuffle(pool_in)
            pool_in = pool_in[:sample_neighbors]
            neighbors = [([e], f"add {e}") for e in pool_in]
        else:
            pool_out = list(current)
            pool_in = [e for e in candidate_edges if e not in current_set]

            rng.shuffle(pool_out)
            rng.shuffle(pool_in)

            neighbors = []
            for e_out in pool_out[: min(len(pool_out), max(1, sample_neighbors // 5))]:
                for e_in in pool_in[: min(len(pool_in), sample_neighbors)]:
                    neigh = [e for e in current if e != e_out] + [e_in]
                    if len(set(neigh)) == len(neigh) and len(neigh) <= max_upgrades:
                        neighbors.append((neigh, f"swap {e_out} -> {e_in}"))
                if len(neighbors) >= sample_neighbors:
                    break

            if len(current) < max_upgrades:
                for e_in in pool_in[: max(1, sample_neighbors // 3)]:
                    neighbors.append((current + [e_in], f"add {e_in}"))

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
            "improved": improved,
            "neighbors_checked": len(neighbors),
        })

        if not improved:
            break

    return {
        "best_cost": best_cost,
        "best_upgrades": list(current),
        "history": history,
        "best_flows": best_flows,
    }
