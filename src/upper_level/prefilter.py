from __future__ import annotations

from typing import Dict, List, Tuple

from src.lower_level.assignment import solve_lower_level_shortest_paths
from src.network.types import NetworkData, ODPair, SegmentKey
from src.bilevel.problem import BilevelBikeNetworkProblem


def compute_segment_flows_baseline(
    net: NetworkData,
    od_list: List[ODPair],
) -> Dict[SegmentKey, float]:
    ll = solve_lower_level_shortest_paths(net, od_list, z={})
    edge_flows = ll.get("edge_flows", {})

    segment_flows: Dict[SegmentKey, float] = {}
    for edge, flow in edge_flows.items():
        attrs = net.edges.get(edge)
        if attrs is None:
            continue
        seg = attrs.segment_key
        segment_flows[seg] = segment_flows.get(seg, 0.0) + float(flow)

    return segment_flows

#ranking candidates
def rank_candidates_by_flow_per_cost(
    problem: BilevelBikeNetworkProblem,
    segment_flows: Dict[SegmentKey, float],
    min_flow: float = 0.0,
) -> List[Tuple[SegmentKey, float, float, float]]:
    ranked: List[Tuple[SegmentKey, float, float, float]] = []

    for seg in problem.candidates:
        flow = float(segment_flows.get(seg, 0.0))
        if flow < min_flow:
            continue

        cost = max(float(problem.segment_cost(seg)), 1e-9)
        score = flow / cost
        ranked.append((seg, score, flow, cost))

    ranked.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return ranked

#selecting prefilter candidates
def select_prefiltered_candidates(
    problem: BilevelBikeNetworkProblem,
    segment_flows: Dict[SegmentKey, float],
    top_k: int,
    min_flow: float = 0.0,
) -> List[SegmentKey]:
    ranked = rank_candidates_by_flow_per_cost(
        problem=problem,
        segment_flows=segment_flows,
        min_flow=min_flow,
    )

    if top_k <= 0:
        selected = [seg for seg, _, _, _ in ranked]
    else:
        selected = [seg for seg, _, _, _ in ranked[: min(top_k, len(ranked))]]

    if not selected:
        return list(problem.candidates)

    return selected
