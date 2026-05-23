from __future__ import annotations

import json
import pandas as pd
import geopandas as gpd
from typing import Dict, List, Tuple
from pathlib import Path

from src.network.types import NetworkData, Node, EdgeAttrs, ODPair, NodeId, EdgeKey, SegmentKey


def _merge_parallel_edge_attrs(existing: EdgeAttrs, new: EdgeAttrs) -> EdgeAttrs:
    has_facility = (
        existing.has_existing_bike_facility or new.has_existing_bike_facility
    )

    best = existing if existing.base_penalty <= new.base_penalty else new

    can_upgrade = existing.can_upgrade or new.can_upgrade
    upgrade_cost = min(
        c for c in (existing.upgrade_cost, new.upgrade_cost) if c > 0
    ) if (existing.upgrade_cost > 0 or new.upgrade_cost > 0) else 0.0
    upgrade_delta_penalty = max(
        existing.upgrade_delta_penalty,
        new.upgrade_delta_penalty,
    )

    return EdgeAttrs(
        segment_key=best.segment_key,
        length=min(existing.length, new.length),
        road_class=best.road_class,
        base_penalty=min(existing.base_penalty, new.base_penalty),
        can_upgrade=can_upgrade,
        upgrade_cost=upgrade_cost,
        upgrade_delta_penalty=upgrade_delta_penalty,
        has_existing_bike_facility=has_facility,
    )


def load_wuerzburg_network(
    nodes_path: str,
    edges_path: str,
    use_gpkg: bool = False,
    cost_per_km_upgrade: float = 500_000.0,
    restrict_upgrades_to_arterials: bool = True,
    exclude_highway_types: set | None = None,
) -> NetworkData:
    if use_gpkg:
        nodes_gdf = gpd.read_file(nodes_path, layer="nodes")
        edges_gdf = gpd.read_file(edges_path, layer="edges")

        nodes_df = nodes_gdf.copy()
        nodes_df["x"] = nodes_gdf.geometry.x
        nodes_df["y"] = nodes_gdf.geometry.y

        edges_df = edges_gdf.copy()
    else:
        # Load from CSV
        nodes_df = pd.read_csv(nodes_path, index_col=0)
        edges_df = pd.read_csv(edges_path, index_col=[0, 1, 2])  
    
    n_edges_before = len(edges_df)
    if exclude_highway_types:
        def norm_highway(hw):
            if isinstance(hw, list):
                return hw[0] if len(hw) > 0 else None
            return str(hw).lower()
        
        if "highway_norm" not in edges_df.columns:
            edges_df["highway_norm"] = edges_df["highway"].apply(norm_highway)
        else:
            edges_df["highway_norm"] = edges_df["highway_norm"].apply(lambda x: str(x).lower())
        
        edges_df = edges_df[~edges_df["highway_norm"].isin(exclude_highway_types)].copy()
    
    n_edges_after = len(edges_df)
    n_self_loops_in_source = 0

    nodes: Dict[NodeId, Node] = {}
    for node_id, row in nodes_df.iterrows():
        nodes[int(node_id)] = Node(
            id=int(node_id),
            x=float(row["x"]),
            y=float(row["y"]),
        )

    edges: Dict[EdgeKey, EdgeAttrs] = {}

    arterial_highways = {
        "primary", "secondary", "tertiary", "trunk",
        "primary_link", "secondary_link", "tertiary_link", "trunk_link",
    }

    for idx, row in edges_df.iterrows():
        if isinstance(idx, tuple):
            u, v, k = idx
        else:
            u = int(row["u"]) if "u" in row else int(row.name)
            v = int(row["v"])
            k = int(row.get("key", 0))

        u, v = int(u), int(v)

        if u == v:
            n_self_loops_in_source += 1
            continue

        seg = frozenset({u, v})

        length = float(row.get("length", 100.0))
        highway = str(row.get("highway_norm", row.get("highway", "residential"))).lower()

        road_class = "arterial" if highway in arterial_highways else "local"
        raw_upgradeable = bool(int(row.get("upgradeable", 0)))
        can_upgrade = raw_upgradeable and (
            (not restrict_upgrades_to_arterials) or (road_class == "arterial")
        )

        upgrade_cost = (length / 1000.0) * float(cost_per_km_upgrade) if can_upgrade else 0.0

        penalty_map = {
            "cycleway": 0.0,
            "living_street": 0.1,
            "residential": 0.2,
            "unclassified": 0.3,
            "tertiary": 0.5,
            "secondary": 0.8,
            "primary": 1.2,
            "trunk": 1.4,
        }
        base_penalty = penalty_map.get(highway, 0.4)

        has_facility = bool(int(row.get("existing_bike_facility", 0)))
        if has_facility:
            base_penalty *= 0.3

        upgrade_delta_penalty = base_penalty * 0.7 if can_upgrade else 0.0

        edge_attrs = EdgeAttrs(
            segment_key=seg,
            length=length,
            road_class=road_class,
            base_penalty=base_penalty,
            can_upgrade=can_upgrade,
            upgrade_cost=upgrade_cost,
            upgrade_delta_penalty=upgrade_delta_penalty,
            has_existing_bike_facility=has_facility,
        )

        if (u, v) in edges:
            edges[(u, v)] = _merge_parallel_edge_attrs(edges[(u, v)], edge_attrs)
        else:
            edges[(u, v)] = edge_attrs

    seg_has_facility = {
        a.segment_key for a in edges.values() if a.has_existing_bike_facility
    }
    if seg_has_facility:
        edges = {
            (u, v): EdgeAttrs(
                segment_key=a.segment_key,
                length=a.length,
                road_class=a.road_class,
                base_penalty=a.base_penalty,
                can_upgrade=False if a.segment_key in seg_has_facility else a.can_upgrade,
                upgrade_cost=0.0 if a.segment_key in seg_has_facility else a.upgrade_cost,
                upgrade_delta_penalty=0.0 if a.segment_key in seg_has_facility else a.upgrade_delta_penalty,
                has_existing_bike_facility=a.has_existing_bike_facility,
            )
            for (u, v), a in edges.items()
        }

    meta = {
        "kind": "wuerzburg_real",
        "source": "osmnx",
        "nodes_path": str(nodes_path),
        "edges_path": str(edges_path),
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_edges_before_filter": n_edges_before,
        "n_edges_after_filter": n_edges_after,
        "n_self_loops_dropped": n_self_loops_in_source,
        "exclude_highway_types": list(exclude_highway_types) if exclude_highway_types else [],
        "cost_per_km_upgrade_eur": float(cost_per_km_upgrade),
        "restrict_upgrades_to_arterials": bool(restrict_upgrades_to_arterials),
    }

    return NetworkData(nodes=nodes, edges=edges, meta=meta)


def load_wuerzburg_od_pairs(
    od_path: str,
    default_demand: float = 10.0,
    demand_min: float = 5.0,
    demand_max: float = 30.0,
    seed: int = 42,
) -> List[ODPair]:

    import random

    with open(od_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pairs = data["pairs"]  # List of [origin, destination]

    # Generate random demands 
    rng = random.Random(seed)

    od_list: List[ODPair] = []
    for o, d in pairs:
        demand = rng.uniform(demand_min, demand_max)
        od_list.append(ODPair(
            origin=int(o),
            destination=int(d),
            demand=float(demand),
        ))

    return od_list


def seg_to_list(seg: SegmentKey) -> List[int]:
    """Helper to convert frozenset segment key to sorted list for JSON serialization."""
    return sorted(list(seg))
