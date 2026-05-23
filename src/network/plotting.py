from __future__ import annotations
from typing import Dict, Optional
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx

from src.network.types import NetworkData, SegmentKey


def plot_network(
    net: NetworkData,
    z: Optional[Dict[SegmentKey, int]] = None,
    title: str | None = None,
    show: bool = True,
    save_path: str | None = None,
    highlight_existing_bike_facilities: bool = False,
    node_size: float = 20,
):

    if z is None:
        z = {}

    # Build graph for plotting
    G = nx.DiGraph()
    pos = {nid: (n.x, n.y) for nid, n in net.nodes.items()}
    G.add_nodes_from(net.nodes.keys())

    for (u, v), attrs in net.edges.items():
        if u == v:
            continue
        upgraded = bool(z.get(attrs.segment_key, 0))
        G.add_edge(
            u,
            v,
            road_class=attrs.road_class,
            upgraded=upgraded,
            has_existing_bike_facility=attrs.has_existing_bike_facility,
            segment_key=attrs.segment_key,
        )

    plt.figure(figsize=(9, 9))

    # Draw nodes
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_size,
        node_color="black"
    )


    local_edges = []
    arterial_edges = []
    existing_facility_edges = []
    upgraded_edges = set()

    for (u, v) in G.edges():
        attrs = G[u][v]

        if attrs["road_class"] == "local":
            local_edges.append((u, v))
        else:
            arterial_edges.append((u, v))

        if highlight_existing_bike_facilities and attrs["has_existing_bike_facility"]:
            existing_facility_edges.append((u, v))

        if attrs["upgraded"]:
            upgraded_edges.add((u, v))

    # Draw local edges thin
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=local_edges,
        width=0.6,
        edge_color="gray",
        arrows=False,
        alpha=0.7,
    )

    # Draw arterial edges
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=arterial_edges,
        width=1.5,
        edge_color="black",
        arrows=False,
        alpha=0.8,
    )

    if existing_facility_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=existing_facility_edges,
            width=2.6,
            edge_color="tab:green",
            arrows=False,
            alpha=0.9,
        )

    # Draw upgraded edges 
    if upgraded_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=list(upgraded_edges),
            width=3.0,
            edge_color="red",
            arrows=False,
            alpha=0.9,
        )

    if highlight_existing_bike_facilities and existing_facility_edges:
        legend_handles = [
            Line2D([0], [0], color="gray", lw=1.2, label="Local roads"),
            Line2D([0], [0], color="black", lw=1.8, label="Arterials"),
            Line2D([0], [0], color="tab:green", lw=2.8, label="Existing bike facilities"),
        ]
        if upgraded_edges:
            legend_handles.append(Line2D([0], [0], color="red", lw=3.0, label="Upgraded segments"))
        plt.legend(handles=legend_handles, loc="upper right", frameon=True)

    if title:
        plt.title(title)

    plt.axis("equal")
    plt.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
