from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Any, FrozenSet, Optional

NodeId = int
EdgeKey = Tuple[NodeId, NodeId]
SegmentKey = FrozenSet[NodeId]  

# network specifications
@dataclass(frozen=True)
class Node:
    id: NodeId
    x: float
    y: float


@dataclass(frozen=True)
class EdgeAttrs:
    segment_key: SegmentKey

    length: float
    road_class: str              
    base_penalty: float           
    can_upgrade: bool
    upgrade_cost: float           
    upgrade_delta_penalty: float  
    has_existing_bike_facility: bool = False

    def effective_penalty(self, upgraded: bool) -> float:
        if upgraded and self.can_upgrade:
            return max(0.0, self.base_penalty - self.upgrade_delta_penalty)
        return self.base_penalty


@dataclass(frozen=True)
class ODPair:
    origin: NodeId
    destination: NodeId
    demand: float


@dataclass
class NetworkData:
    nodes: Dict[NodeId, Node]
    edges: Dict[EdgeKey, EdgeAttrs]  
    meta: Dict[str, Any]
