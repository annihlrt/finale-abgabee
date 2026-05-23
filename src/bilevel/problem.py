from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.network.types import NetworkData, ODPair, SegmentKey
from src.lower_level.assignment import solve_lower_level_shortest_paths


@dataclass(frozen=True)
class BilevelParams:
    alpha: float = 1.0  # weight for length/time
    beta: float = 1.0   # weight for stress/penalty


class BilevelBikeNetworkProblem:
  
    def __init__(
        self,
        net: NetworkData,
        od_list: List[ODPair],
        budget: float,
        params: Optional[BilevelParams] = None,
    ) -> None:
        self.net = net
        self.od_list = od_list
        self.budget = float(budget)
        self.params = params or BilevelParams()

        # Precompute segment-level info 
        self._segment_cost: Dict[SegmentKey, float] = {}
        self._segment_feasible: Dict[SegmentKey, bool] = {}
        for (_, _), a in self.net.edges.items():
            seg = a.segment_key
            self._segment_feasible[seg] = self._segment_feasible.get(seg, False) or bool(a.can_upgrade)
            if a.upgrade_cost > 0:
                self._segment_cost[seg] = max(self._segment_cost.get(seg, 0.0), float(a.upgrade_cost))

        # Candidate segments 
        self.candidates: List[SegmentKey] = [
            seg for seg, feas in self._segment_feasible.items()
            if feas and self._segment_cost.get(seg, 0.0) > 0
        ]

    def segment_cost(self, seg: SegmentKey) -> float:
        return float(self._segment_cost.get(seg, 0.0))

    def budget_used(self, z: Dict[SegmentKey, int]) -> float:
        used = 0.0
        for seg, val in z.items():
            if int(val) == 1:
                used += self.segment_cost(seg)
        return used

    def is_feasible(self, z: Dict[SegmentKey, int]) -> bool:
        # Only allow candidates and respect budget
        for seg, val in z.items():
            if int(val) == 1 and seg not in self._segment_feasible:
                return False
            if int(val) == 1 and not self._segment_feasible.get(seg, False):
                return False
        return self.budget_used(z) <= self.budget + 1e-9

    def evaluate(self, z: Optional[Dict[SegmentKey, int]] = None) -> Dict:
        """
        Runs LL with decision z and returns:
          - objective
          - edge_flows
          - od_costs
          - used_budget
        """
        if z is None:
            z = {}

        # Budget feasibility check 
        if not self.is_feasible(z):
            return {
                "objective": float("inf"),
                "edge_flows": {},
                "od_costs": {},
                "used_budget": self.budget_used(z),
                "feasible": False,
            }

        ll = solve_lower_level_shortest_paths(
            self.net, self.od_list, z,
            alpha=self.params.alpha,
            beta=self.params.beta,
        )

        return {
            "objective": float(ll["objective"]),
            "edge_flows": ll["edge_flows"],
            "od_costs": ll["od_costs"],
            "used_budget": self.budget_used(z),
            "feasible": True,
        }