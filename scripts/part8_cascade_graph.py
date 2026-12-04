import json
from pathlib import Path
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

SEGMENTS_RISK_PATH = Path("data/cache/risk_ttb/segment_ttb_risk.geojson")
ASSETS_PATH = Path("data/cache/osm/rural_assets_2km.geojson")
FLOOD_SHADOW_PATH = Path("data/cache/flood_shadow/flood_shadow_zones.geojson")
OUT_DIR = Path("data/cache/cascade_graph")
OUT_NODES_CSV = OUT_DIR / "cascade_node_scores.csv"
OUT_EDGES_CSV = OUT_DIR / "cascade_edges.csv"
OUT_SUMMARY = OUT_DIR / "cascade_summary.json"

ALPHA = 0.65
ITERATIONS = 3
MAX_BANK_TO_ASSET_DIST_M = 2000.0
MAX_ASSET_TO_ROAD_DIST_M = 1500.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_gdf = gpd.read_file(SEGMENTS_RISK_PATH)
    assets_gdf = gpd.read_file(ASSETS_PATH)
    flood_gdf = gpd.read_file(FLOOD_SHADOW_PATH) if FLOOD_SHADOW_PATH.exists() else None

    if flood_gdf is not None and not flood_gdf.empty and flood_gdf.crs != seg_gdf.crs:
        flood_gdf = flood_gdf.to_crs(seg_gdf.crs)
    if not assets_gdf.empty and assets_gdf.crs != seg_gdf.crs:
        assets_gdf = assets_gdf.to_crs(seg_gdf.crs)

    flood_union = flood_gdf.geometry.union_all() if (flood_gdf is not None and not flood_gdf.empty) else None

    G = nx.DiGraph()
    base_scores = {}
    node_meta = []

    # 1. Bank segment nodes
    for idx, row in seg_gdf.iterrows():
        nid = f"bank::{row['unit_id']}"
        score = float(row.get("composite_risk_score", 0.0) or 0.0)
        in_low_hand = bool(flood_union.intersects(row.geometry)) if flood_union is not None else False
        G.add_node(nid, node_type="bank_segment", base_score=score, in_low_hand=in_low_hand)
        base_scores[nid] = score
        node_meta.append({
            "node_id": nid,
            "node_type": "bank_segment",
            "label": row.get("unit_id"),
            "in_low_hand_basin": in_low_hand,
            "base_score": round(score, 6),
        })

    # 2. Asset nodes (settlements/buildings, critical facilities, roads)
    road_nodes = []
    non_road_nodes = []
    for idx, row in assets_gdf.iterrows():
        cat = row.get("asset_category", "asset")
        ntype = "road_segment" if cat == "road" else ("critical_facility" if cat in {"school", "health_facility"} else "village_settlement")
        nid = f"asset::{cat}_{row.get('osm_type', 'el')}_{row.get('osm_id', idx)}"
        pt = row.geometry.centroid
        in_low_hand = bool(flood_union.intersects(row.geometry)) if flood_union is not None else False
        G.add_node(nid, node_type=ntype, base_score=0.0, in_low_hand=in_low_hand, geom=pt)
        base_scores[nid] = 0.0
        node_meta.append({
            "node_id": nid,
            "node_type": ntype,
            "label": (str(row.get("name")).strip() if (row.get("name") is not None and str(row.get("name")).strip() and str(row.get("name")).strip().lower() != "nan") else f"{cat}_{row.get('osm_id', idx)}"),
            "in_low_hand_basin": in_low_hand,
            "base_score": 0.0,
        })
        if ntype == "road_segment":
            road_nodes.append((nid, pt, in_low_hand))
        else:
            non_road_nodes.append((nid, pt, ntype, in_low_hand))

    # 3. Edges: Bank segments -> inland villages/facilities/roads within same low-HAND zone & distance
    bank_items = [
        (f"bank::{r['unit_id']}", r.geometry.centroid, bool(flood_union.intersects(r.geometry)) if flood_union is not None else False)
        for _, r in seg_gdf.iterrows()
    ]
    all_asset_items = [(n["node_id"], G.nodes[n["node_id"]]["geom"], n["in_low_hand_basin"]) for n in node_meta if n["node_type"] != "bank_segment"]

    edge_rows = []
    for b_id, b_pt, b_low in bank_items:
        for a_id, a_pt, a_low in all_asset_items:
            if b_low and a_low:
                dist_m = float(b_pt.distance(a_pt))
                if 0 < dist_m <= MAX_BANK_TO_ASSET_DIST_M:
                    # Inverse distance weight scaled by low-HAND basin coupling
                    w = round(min(1.0, (250.0 / max(dist_m, 50.0)) * 0.25), 6)
                    if w > 0:
                        G.add_edge(b_id, a_id, weight=w, relation="low_hand_cascade", dist_m=round(dist_m, 2))
                        edge_rows.append({"source": b_id, "target": a_id, "weight": w, "relation": "low_hand_cascade", "dist_m": round(dist_m, 2)})

    # 4. Edges: Inland settlements/facilities -> nearby evacuation roads
    for s_id, s_pt, _, _ in non_road_nodes:
        nearest_roads = []
        for r_id, r_pt, _ in road_nodes:
            d = float(s_pt.distance(r_pt))
            if d <= MAX_ASSET_TO_ROAD_DIST_M:
                nearest_roads.append((d, r_id))
        nearest_roads.sort(key=lambda x: x[0])
        for d, r_id in nearest_roads[:2]:
            w = round(min(0.5, (150.0 / max(d, 50.0)) * 0.15), 6)
            if w > 0:
                G.add_edge(s_id, r_id, weight=w, relation="evacuation_access", dist_m=round(d, 2))
                edge_rows.append({"source": s_id, "target": r_id, "weight": w, "relation": "evacuation_access", "dist_m": round(d, 2)})

    # 5. Three iterations of damped weighted risk propagation: Score(u) <- Score(u) + alpha * sum_{v->u} w_vu * Score(v)
    scores = dict(base_scores)
    for _ in range(ITERATIONS):
        prev = dict(scores)
        for u in G.nodes():
            incoming_sum = 0.0
            for v, _, data in G.in_edges(u, data=True):
                incoming_sum += float(data.get("weight", 0.0)) * prev.get(v, 0.0)
            scores[u] = prev[u] + ALPHA * incoming_sum

    for item in node_meta:
        nid = item["node_id"]
        item["cascade_score"] = round(float(scores[nid]), 6)
        item["cascade_gain"] = round(float(scores[nid] - item["base_score"]), 6)

    nodes_df = pd.DataFrame(node_meta).sort_values(by="cascade_score", ascending=False).reset_index(drop=True)
    edges_df = pd.DataFrame(edge_rows)

    nodes_df.to_csv(OUT_NODES_CSV, index=False)
    edges_df.to_csv(OUT_EDGES_CSV, index=False)

    inland_df = nodes_df[nodes_df["node_type"].isin(["village_settlement", "critical_facility", "road_segment"])]
    summary = {
        "total_nodes": int(G.number_of_nodes()),
        "total_edges": int(G.number_of_edges()),
        "iterations": ITERATIONS,
        "alpha": ALPHA,
        "top_10_inland_cascade_nodes": inland_df.head(10).to_dict(orient="records"),
        "outputs": {
            "nodes_csv": str(OUT_NODES_CSV),
            "edges_csv": str(OUT_EDGES_CSV),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
