from __future__ import annotations
from typing import Dict, Tuple, List, Optional
import networkx as nx

from src.network.types import NetworkData, ODPair, EdgeKey, SegmentKey

try:
    import numpy as _np
    import scipy.sparse as _sp
    import scipy.sparse.csgraph as _csg
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class FastSolver:

    def __init__(
        self,
        net: NetworkData,
        z: Optional[Dict[SegmentKey, int]] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        if not HAS_SCIPY:
            raise ImportError("scipy is required for FastSolver")

        z = z or {}
        self.alpha = alpha
        self.beta = beta

        node_ids = sorted(net.nodes.keys())
        self.node_to_idx: Dict[int, int] = {nid: i for i, nid in enumerate(node_ids)}
        self.n = len(node_ids)

        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        self._seg_info: Dict[SegmentKey, List[Tuple]] = {}

        for (u, v), attrs in net.edges.items():
            ui = self.node_to_idx[u]
            vi = self.node_to_idx[v]
            base_w = alpha * attrs.length + beta * attrs.effective_penalty(False)
            upg_w = (
                alpha * attrs.length + beta * attrs.effective_penalty(True)
                if attrs.can_upgrade else base_w
            )
            upgraded = bool(z.get(attrs.segment_key, 0))
            rows.append(ui)
            cols.append(vi)
            data.append(upg_w if upgraded else base_w)

            seg = attrs.segment_key
            if seg not in self._seg_info:
                self._seg_info[seg] = []
            self._seg_info[seg].append((u, v, base_w, upg_w))

        self._csr = _sp.csr_matrix(
            (_np.array(data, dtype=_np.float64), (rows, cols)),
            shape=(self.n, self.n),
        )
        self._csr.sort_indices()

        self._edge_data_idx: Dict[Tuple[int, int], int] = {}
        for (u, v) in net.edges.keys():
            ui = self.node_to_idx[u]
            vi = self.node_to_idx[v]
            start = int(self._csr.indptr[ui])
            end = int(self._csr.indptr[ui + 1])
            pos_in_row = int(_np.searchsorted(self._csr.indices[start:end], vi))
            self._edge_data_idx[(u, v)] = start + pos_in_row


    def _apply_delta(
        self,
        segs_on: Optional[List[SegmentKey]],
        segs_off: Optional[List[SegmentKey]],
    ) -> List[Tuple[int, float]]:
        """Temporarily modify CSR weights. Returns list of (idx, old_val) for restoration."""
        modified: List[Tuple[int, float]] = []
        if segs_on:
            for seg in segs_on:
                for u, v, _base_w, upg_w in self._seg_info.get(seg, []):
                    idx = self._edge_data_idx[(u, v)]
                    modified.append((idx, float(self._csr.data[idx])))
                    self._csr.data[idx] = upg_w
        if segs_off:
            for seg in segs_off:
                for u, v, base_w, _upg_w in self._seg_info.get(seg, []):
                    idx = self._edge_data_idx[(u, v)]
                    modified.append((idx, float(self._csr.data[idx])))
                    self._csr.data[idx] = base_w
        return modified

    def _restore(self, modified: List[Tuple[int, float]]) -> None:
        for idx, old_val in modified:
            self._csr.data[idx] = old_val

    def _batch_dijkstra(self, od_list: List[ODPair]) -> float:
        """Run batch Dijkstra for all unique origins and sum q*cost over OD pairs."""
        od_valid = [
            (od.origin, od.destination, od.demand)
            for od in od_list if od.origin != od.destination and od.demand > 0
        ]
        if not od_valid:
            return 0.0

        unique_origins = list({o for o, _d, _q in od_valid})
        src_indices = [self.node_to_idx[o] for o in unique_origins]
        origin_row = {o: i for i, o in enumerate(unique_origins)}

        dist = _csg.dijkstra(
            self._csr, directed=True, indices=src_indices,
            return_predecessors=False,
        )

        total = 0.0
        for o, d, q in od_valid:
            cost = dist[origin_row[o], self.node_to_idx[d]]
            total += q * (cost if _np.isfinite(cost) else 1e9)
        return total


    def evaluate_objective(
        self,
        od_list: List[ODPair],
        segs_on: Optional[List[SegmentKey]] = None,
        segs_off: Optional[List[SegmentKey]] = None,
    ) -> float:
        modified = self._apply_delta(segs_on, segs_off)
        try:
            return self._batch_dijkstra(od_list)
        finally:
            self._restore(modified)

    def commit_upgrade(self, seg: SegmentKey) -> None:
        """Permanently apply upgrade for seg (call after greedy/LS commits it)."""
        for u, v, _base_w, upg_w in self._seg_info.get(seg, []):
            self._csr.data[self._edge_data_idx[(u, v)]] = upg_w

    def commit_downgrade(self, seg: SegmentKey) -> None:
        """Permanently remove upgrade for seg (call after LS removes it)."""
        for u, v, base_w, _upg_w in self._seg_info.get(seg, []):
            self._csr.data[self._edge_data_idx[(u, v)]] = base_w


def build_nx_graph(
    net: NetworkData,
    z: Dict[SegmentKey, int],
    alpha: float = 1.0,
    beta: float = 1.0,
) -> nx.DiGraph:
    G = nx.DiGraph()
    for nid, n in net.nodes.items():
        G.add_node(nid, x=n.x, y=n.y)

    for (u, v), attrs in net.edges.items():
        upgraded = bool(z.get(attrs.segment_key, 0))
        w = alpha * attrs.length + beta * attrs.effective_penalty(upgraded)
        G.add_edge(u, v, weight=w)

    return G


def solve_lower_level_shortest_paths(
    net: NetworkData,
    od_list: List[ODPair],
    z: Optional[Dict[SegmentKey, int]] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Dict:
    if z is None:
        z = {}

    G = build_nx_graph(net, z, alpha=alpha, beta=beta)

    edge_flows: Dict[EdgeKey, float] = {}
    od_costs: Dict[Tuple[int, int], float] = {}

    total_obj = 0.0

    for od in od_list:
        o, d, q = od.origin, od.destination, od.demand
        if o == d or q <= 0:
            continue

        try:
            path = nx.shortest_path(G, o, d, weight="weight")
            cost = nx.path_weight(G, path, weight="weight")
        except nx.NetworkXNoPath:
            cost = 1e9
            path = [o, d]

        od_costs[(o, d)] = cost
        total_obj += q * cost

        for i in range(len(path) - 1):
            e = (path[i], path[i + 1])
            edge_flows[e] = edge_flows.get(e, 0.0) + q

    return {"objective": total_obj, "edge_flows": edge_flows, "od_costs": od_costs}


def all_or_nothing_assignment(G, od_demands, edge_cost_attr="cost"):
    edge_flow = { (u, v): 0.0 for u, v in G.edges() }

    for o, d, q in od_demands:
        path = nx.shortest_path(G, o, d, weight=edge_cost_attr)
        for i in range(len(path)-1):
            u, v = path[i], path[i+1]
            edge_flow[(u, v)] += q

    return edge_flow