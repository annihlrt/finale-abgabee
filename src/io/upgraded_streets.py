from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


def _segment_key(u: Any, v: Any) -> Tuple[int, int]:
    u_i = int(u)
    v_i = int(v)
    return (u_i, v_i) if u_i <= v_i else (v_i, u_i)


def _parse_list_like(value: Any) -> List[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]

    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple, set)):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except Exception:
            pass

    return [s]


def _join_unique(values: Iterable[str], sep: str = " | ") -> str:
    cleaned = sorted({str(v).strip() for v in values if str(v).strip() and str(v).strip().lower() not in {"nan", "none"}})
    return sep.join(cleaned)


def _load_osm_segment_lookup(source_edges_csv: Path) -> Dict[Tuple[int, int], Dict[str, Any]]:
    df = pd.read_csv(source_edges_csv)
    if "u" not in df.columns or "v" not in df.columns:
        raise ValueError(f"CSV must contain columns 'u' and 'v': {source_edges_csv}")

    df = df.copy()
    df["u"] = pd.to_numeric(df["u"], errors="coerce")
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.dropna(subset=["u", "v"])
    df["u"] = df["u"].astype(int)
    df["v"] = df["v"].astype(int)

    lookup_raw: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for _, row in df.iterrows():
        seg = _segment_key(row["u"], row["v"])
        entry = lookup_raw.setdefault(
            seg,
            {
                "names": set(),
                "highways": set(),
                "osmids": set(),
                "lengths": [],
            },
        )

        for name in _parse_list_like(row.get("name", None)):
            entry["names"].add(name)

        for hw in _parse_list_like(row.get("highway", None)):
            entry["highways"].add(hw)

        for osmid in _parse_list_like(row.get("osmid", None)):
            entry["osmids"].add(osmid)

        try:
            length = float(row.get("length", float("nan")))
            if pd.notna(length):
                entry["lengths"].append(length)
        except Exception:
            pass

    lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for seg, raw in lookup_raw.items():
        names = _join_unique(raw["names"])
        highways = _join_unique(raw["highways"])
        osmids = _join_unique(raw["osmids"])

        lengths = raw["lengths"]
        mean_length = float(sum(lengths) / len(lengths)) if lengths else None

        lookup[seg] = {
            "street_names": names if names else "(unnamed)",
            "highway_types": highways if highways else "(unknown)",
            "osmids": osmids,
            "osm_length_m": mean_length,
        }

    return lookup


def _load_model_segment_lookup(run_edges_json: Path) -> Dict[Tuple[int, int], Dict[str, Any]]:
    with open(run_edges_json, "r", encoding="utf-8") as f:
        edges = json.load(f)

    lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for e in edges:
        segment = e.get("segment", None)
        if not isinstance(segment, list) or len(segment) < 2:
            continue
        seg = _segment_key(segment[0], segment[1])
        entry = lookup.setdefault(
            seg,
            {
                "upgrade_cost_eur": 0.0,
                "length_m": 0.0,
                "road_class": "",
                "has_existing_bike_facility": False,
            },
        )

        entry["upgrade_cost_eur"] = max(float(entry["upgrade_cost_eur"]), float(e.get("upgrade_cost", 0.0)))
        entry["length_m"] = max(float(entry["length_m"]), float(e.get("length", 0.0)))
        entry["has_existing_bike_facility"] = bool(entry["has_existing_bike_facility"]) or bool(
            e.get("has_existing_bike_facility", False)
        )
        road_class = str(e.get("road_class", "")).strip()
        if road_class:
            entry["road_class"] = road_class

    return lookup


def _export_map_gpkg(
    detailed_rows: List[Dict[str, Any]],
    source_edges_gpkg: Path,
    source_edges_gpkg_layer: str,
    out_path: Path,
) -> Optional[str]:
    if not detailed_rows:
        return None
    if not source_edges_gpkg.exists():
        return None

    try:
        import geopandas as gpd
    except Exception:
        return None

    try:
        gdf = gpd.read_file(source_edges_gpkg, layer=source_edges_gpkg_layer)
    except Exception:
        return None

    if "u" not in gdf.columns or "v" not in gdf.columns:
        return None

    gdf = gdf.copy()
    gdf["segment_key"] = gdf.apply(lambda r: f"{min(int(r['u']), int(r['v']))}_{max(int(r['u']), int(r['v']))}", axis=1)

    detailed_df = pd.DataFrame(detailed_rows)
    if detailed_df.empty:
        return None

    detailed_df["segment_key"] = detailed_df.apply(
        lambda r: f"{min(int(r['segment_u']), int(r['segment_v']))}_{max(int(r['segment_u']), int(r['segment_v']))}",
        axis=1,
    )

    join_df = detailed_df[["budget", "solver", "street_names", "segment_key"]].drop_duplicates()
    merged = gdf.merge(join_df, on="segment_key", how="inner")
    if merged.empty:
        return None

    keep_cols = [
        c
        for c in [
            "budget",
            "solver",
            "street_names",
            "u",
            "v",
            "key",
            "name",
            "highway",
            "length",
            "geometry",
        ]
        if c in merged.columns
    ]
    merged = merged[keep_cols]

    merged.to_file(out_path, layer="upgraded_edges", driver="GPKG")
    return str(out_path)


def export_upgraded_street_reports(
    run_dir: str,
    source_edges_csv: str,
    source_edges_gpkg: Optional[str] = None,
    source_edges_gpkg_layer: str = "edges",
) -> Dict[str, Optional[str]]:

    run_path = Path(run_dir)
    sweep_path = run_path / "sweep_results.json"
    run_edges_path = run_path / "edges.json"

    if not sweep_path.exists():
        raise FileNotFoundError(f"Missing file: {sweep_path}")
    if not run_edges_path.exists():
        raise FileNotFoundError(f"Missing file: {run_edges_path}")

    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep_results = json.load(f)

    osm_lookup = _load_osm_segment_lookup(Path(source_edges_csv))
    model_lookup = _load_model_segment_lookup(run_edges_path)

    detailed_rows: List[Dict[str, Any]] = []

    for entry in sweep_results:
        budget = entry.get("budget", 0)
        solvers = entry.get("solvers", {}) or {}

        for solver_name, solver_data in solvers.items():
            chosen = solver_data.get("chosen_upgrades", []) or []
            for seg in chosen:
                if not isinstance(seg, (list, tuple)) or len(seg) < 2:
                    continue

                seg_key = _segment_key(seg[0], seg[1])
                osm = osm_lookup.get(
                    seg_key,
                    {
                        "street_names": "(unknown)",
                        "highway_types": "(unknown)",
                        "osmids": "",
                        "osm_length_m": None,
                    },
                )
                model = model_lookup.get(seg_key, {})
                has_existing_bike_facility = bool(model.get("has_existing_bike_facility", False))

                length_m = model.get("length_m", None)
                if not length_m:
                    length_m = osm.get("osm_length_m", None)

                detailed_rows.append(
                    {
                        "budget": budget,
                        "solver": solver_name,
                        "segment_u": int(seg_key[0]),
                        "segment_v": int(seg_key[1]),
                        "street_names": osm.get("street_names", "(unknown)"),
                        "highway_types": osm.get("highway_types", "(unknown)"),
                        "osmids": osm.get("osmids", ""),
                        "length_m": float(length_m) if length_m is not None else None,
                        "upgrade_cost_eur": float(model.get("upgrade_cost_eur", 0.0)),
                        "road_class": str(model.get("road_class", "")),
                        "has_existing_bike_facility": has_existing_bike_facility,
                    }
                )

    detailed_df = pd.DataFrame(
        detailed_rows,
        columns=[
            "budget",
            "solver",
            "segment_u",
            "segment_v",
            "street_names",
            "highway_types",
            "osmids",
            "length_m",
            "upgrade_cost_eur",
            "road_class",
            "has_existing_bike_facility",
        ],
    )

    if not detailed_df.empty:
        detailed_df = detailed_df.sort_values(by=["budget", "solver", "street_names", "segment_u", "segment_v"])

    detailed_csv = run_path / "upgraded_streets_detailed.csv"
    detailed_df.to_csv(detailed_csv, index=False, encoding="utf-8")

    if detailed_df.empty:
        summary_df = pd.DataFrame(
            columns=[
                "budget",
                "solver",
                "street_names",
                "n_segments",
                "total_length_m",
                "total_upgrade_cost_eur",
                "highway_types",
            ]
        )
        summary_split_df = pd.DataFrame(
            columns=[
                "budget",
                "solver",
                "street_names",
                "existing_bike_facility_status",
                "n_segments",
                "total_length_m",
                "total_upgrade_cost_eur",
                "highway_types",
            ]
        )
    else:
        summary_df = (
            detailed_df.groupby(["budget", "solver", "street_names"], as_index=False)
            .agg(
                n_segments=("segment_u", "count"),
                total_length_m=("length_m", "sum"),
                total_upgrade_cost_eur=("upgrade_cost_eur", "sum"),
                highway_types=("highway_types", lambda s: _join_unique(s, sep=" ; ")),
            )
            .sort_values(by=["budget", "solver", "total_upgrade_cost_eur"], ascending=[True, True, False])
        )

        summary_split_df = (
            detailed_df.groupby(
                ["budget", "solver", "street_names", "has_existing_bike_facility"],
                as_index=False,
            )
            .agg(
                n_segments=("segment_u", "count"),
                total_length_m=("length_m", "sum"),
                total_upgrade_cost_eur=("upgrade_cost_eur", "sum"),
                highway_types=("highway_types", lambda s: _join_unique(s, sep=" ; ")),
            )
        )
        summary_split_df["existing_bike_facility_status"] = summary_split_df["has_existing_bike_facility"].map(
            {
                True: "with_existing_facility",
                False: "without_existing_facility",
            }
        )
        summary_split_df = summary_split_df.drop(columns=["has_existing_bike_facility"])
        summary_split_df = summary_split_df[
            [
                "budget",
                "solver",
                "street_names",
                "existing_bike_facility_status",
                "n_segments",
                "total_length_m",
                "total_upgrade_cost_eur",
                "highway_types",
            ]
        ].sort_values(
            by=["budget", "solver", "street_names", "existing_bike_facility_status", "total_upgrade_cost_eur"],
            ascending=[True, True, True, True, False],
        )

    summary_csv = run_path / "upgraded_streets_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    summary_split_csv = run_path / "upgraded_streets_summary_split_by_facility.csv"
    summary_split_df.to_csv(summary_split_csv, index=False, encoding="utf-8")

    map_gpkg: Optional[str] = None
    if source_edges_gpkg:
        map_gpkg = _export_map_gpkg(
            detailed_rows=detailed_rows,
            source_edges_gpkg=Path(source_edges_gpkg),
            source_edges_gpkg_layer=source_edges_gpkg_layer,
            out_path=run_path / "upgraded_edges_map.gpkg",
        )

    return {
        "detailed_csv": str(detailed_csv),
        "summary_csv": str(summary_csv),
        "summary_split_csv": str(summary_split_csv),
        "map_gpkg": map_gpkg,
    }
