from __future__ import annotations

from typing import Dict
import random

from src.network.types import Node, EdgeAttrs, NetworkData, NodeId, EdgeKey


def _node_id(r: int, c: int, n_cols: int) -> int:
    return r * n_cols + c


def make_grid_arterial_city(
    n_rows: int = 16,
    n_cols: int = 8,
    spacing: float = 100.0,
    arterial_every: int = 3,
    seed: int = 42,
    local_penalty: float = 0.2,
    arterial_penalty: float = 1.0,
    arterial_upgrade_delta: float = 0.8,
    arterial_upgrade_cost: float = 10.0,
    existing_bike_lane_share: float = 0.0,
) -> NetworkData:
    if not (0.0 <= existing_bike_lane_share <= 1.0):
        raise ValueError("existing_bike_lane_share must be in [0, 1]")

    rng = random.Random(seed)

    nodes: Dict[NodeId, Node] = {}
    edges: Dict[EdgeKey, EdgeAttrs] = {}

    for r in range(n_rows):
        for c in range(n_cols):
            nid = _node_id(r, c, n_cols)
            nodes[nid] = Node(id=nid, x=c * spacing, y=r * spacing)

    def is_arterial(r: int, c: int) -> bool:
        return (arterial_every > 0) and (r % arterial_every == 0 or c % arterial_every == 0)

    def add_directed_edge(
        u: int,
        v: int,
        road_class: str,
        length: float,
        seg,
        has_existing_bike_lane: bool,
    ):
        if road_class == "arterial":
            if has_existing_bike_lane:
                base_pen = max(0.0, arterial_penalty - arterial_upgrade_delta)
                can_up = False
                up_cost = 0.0
                up_delta = 0.0
            else:
                base_pen = arterial_penalty
                can_up = True
                up_cost = arterial_upgrade_cost
                up_delta = arterial_upgrade_delta
        else:
            base_pen = local_penalty
            can_up = False
            up_cost = 0.0
            up_delta = 0.0

        edges[(u, v)] = EdgeAttrs(
            segment_key=seg,
            length=length,
            road_class=road_class,
            base_penalty=base_pen,
            can_upgrade=can_up,
            upgrade_cost=up_cost,
            upgrade_delta_penalty=up_delta,
            has_existing_bike_facility=has_existing_bike_lane,
        )

    n_arterial_segments = 0
    n_existing_bike_lane_segments = 0

    for r in range(n_rows):
        for c in range(n_cols):
            u = _node_id(r, c, n_cols)
            for dr, dc in [(1, 0), (0, 1)]: 
                rr, cc = r + dr, c + dc
                if rr < n_rows and cc < n_cols:
                    v = _node_id(rr, cc, n_cols)

                    rc = "arterial" if (is_arterial(r, c) or is_arterial(rr, cc)) else "local"

                    length = spacing
                    seg = frozenset({u, v})  

                    has_existing_bike_lane = False
                    if rc == "arterial":
                        n_arterial_segments += 1
                        has_existing_bike_lane = rng.random() < existing_bike_lane_share
                        if has_existing_bike_lane:
                            n_existing_bike_lane_segments += 1

                    add_directed_edge(u, v, rc, length, seg, has_existing_bike_lane)
                    add_directed_edge(v, u, rc, length, seg, has_existing_bike_lane)

    realized_share = (
        (n_existing_bike_lane_segments / n_arterial_segments)
        if n_arterial_segments > 0
        else 0.0
    )

    meta = {
        "kind": "grid_arterial",
        "n_rows": n_rows,
        "n_cols": n_cols,
        "spacing": spacing,
        "arterial_every": arterial_every,
        "seed": seed,
        "existing_bike_lane_share_requested": existing_bike_lane_share,
        "existing_bike_lane_share_realized": realized_share,
        "n_arterial_segments": n_arterial_segments,
        "n_existing_bike_lane_segments": n_existing_bike_lane_segments,
    }

    return NetworkData(nodes=nodes, edges=edges, meta=meta)
