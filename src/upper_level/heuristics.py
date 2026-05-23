from __future__ import annotations
from typing import Dict, List, Tuple
from src.network.types import NetworkData, ODPair, SegmentKey
from src.upper_level.evaluate import evaluate_design


def greedy_upgrade(net: NetworkData, od_list: List[ODPair], budget: float) -> Dict:
    segment_cost: Dict[SegmentKey, float] = {}
    segment_feasible: Dict[SegmentKey, bool] = {}

    for (u, v), attrs in net.edges.items():
        seg = attrs.segment_key
        segment_feasible[seg] = segment_feasible.get(seg, False) or attrs.can_upgrade
        if attrs.upgrade_cost > 0:
            segment_cost[seg] = max(segment_cost.get(seg, 0.0), attrs.upgrade_cost)

    candidates = [seg for seg, feas in segment_feasible.items() if feas and segment_cost.get(seg, 0.0) > 0]

    z: Dict[SegmentKey, int] = {}
    used = 0.0

    base_obj = evaluate_design(net, od_list, z)
    current_obj = base_obj

    chosen: List[SegmentKey] = []

    while True:
        best = None  

        for seg in candidates:
            if z.get(seg, 0) == 1:
                continue
            c = segment_cost[seg]
            if used + c > budget:
                continue

            z_try = dict(z)
            z_try[seg] = 1
            obj_try = evaluate_design(net, od_list, z_try)
            improvement = current_obj - obj_try
            if improvement <= 1e-9:
                continue

            score = improvement / c
            if best is None or score > best[0]:
                best = (score, obj_try, seg, c, improvement)

        if best is None:
            break

        _, obj_new, seg_best, c_best, _ = best
        z[seg_best] = 1
        used += c_best
        current_obj = obj_new
        chosen.append(seg_best)

    return {
        "baseline_objective": base_obj,
        "final_objective": current_obj,
        "improvement": base_obj - current_obj,
        "budget": budget,
        "used_budget": used,
        "chosen_upgrades": chosen,  
        "z": z,
    }
