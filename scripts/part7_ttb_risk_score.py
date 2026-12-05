import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd

SEGMENTS_PATH = Path("data/cache/segments_500m/segments_500m.geojson")
ASSETS_PATH = Path("data/cache/osm/rural_assets_2km.geojson")
FLOOD_SHADOW_PATH = Path("data/cache/flood_shadow/flood_shadow_zones.geojson")
OUT_DIR = Path("data/cache/risk_ttb")
OUT_GEOJSON = OUT_DIR / "segment_ttb_risk.geojson"
OUT_CSV = OUT_DIR / "segment_ttb_risk.csv"
OUT_SUMMARY = OUT_DIR / "ttb_risk_summary.json"

DEFAULT_UNCERTAINTY = 0.20


def min_max_norm(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    s_min = float(s.min())
    s_max = float(s.max())
    if s_max - s_min <= 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s_min) / (s_max - s_min)


def compute_local_asset_density(seg_gdf: gpd.GeoDataFrame, assets_gdf: gpd.GeoDataFrame) -> pd.Series:
    if assets_gdf is None or assets_gdf.empty:
        return pd.Series(np.zeros(len(seg_gdf)), index=seg_gdf.index)
    if seg_gdf.crs != assets_gdf.crs:
        assets_gdf = assets_gdf.to_crs(seg_gdf.crs)

    sindex = assets_gdf.sindex
    densities = []
    # Use a 500 m radius around each segment to measure local asset density (assets / km^2)
    area_km2 = np.pi * (0.5 ** 2)
    for geom in seg_gdf.geometry:
        buf = geom.buffer(500.0)
        cand_idx = list(sindex.intersection(buf.bounds))
        if not cand_idx:
            densities.append(0.0)
            continue
        sub = assets_gdf.iloc[cand_idx]
        cnt = int(sub.geometry.intersects(buf).sum())
        densities.append(cnt / area_km2)
    return pd.Series(densities, index=seg_gdf.index)


def compute_low_hand_area_km2(seg_gdf: gpd.GeoDataFrame, flood_gdf: gpd.GeoDataFrame) -> pd.Series:
    if flood_gdf is None or flood_gdf.empty:
        return pd.Series(np.zeros(len(seg_gdf)), index=seg_gdf.index)
    if seg_gdf.crs != flood_gdf.crs:
        flood_gdf = flood_gdf.to_crs(seg_gdf.crs)

    areas_km2 = []
    for _, row in seg_gdf.iterrows():
        parent_id = row.get("parent_segment_id")
        matched = gpd.GeoDataFrame()
        if "segment_id" in flood_gdf.columns and parent_id is not None:
            matched = flood_gdf[flood_gdf["segment_id"] == parent_id]
        if matched.empty:
            buf = row.geometry.buffer(500.0)
            matched = flood_gdf[flood_gdf.geometry.intersects(buf)]
        if matched.empty:
            areas_km2.append(0.0)
        else:
            inter_area = float(matched.geometry.area.sum())
            areas_km2.append(inter_area / 1e6)
    return pd.Series(areas_km2, index=seg_gdf.index)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_gdf = gpd.read_file(SEGMENTS_PATH)
    assets_gdf = gpd.read_file(ASSETS_PATH) if ASSETS_PATH.exists() else None
    flood_gdf = gpd.read_file(FLOOD_SHADOW_PATH) if FLOOD_SHADOW_PATH.exists() else None

    d_min = pd.to_numeric(seg_gdf["d_min_m"], errors="coerce").fillna(0.0)
    v_s = pd.to_numeric(seg_gdf["v_s_m_per_yr"], errors="coerce").fillna(0.0)
    mk_p = pd.to_numeric(seg_gdf["mk_p_value"], errors="coerce").fillna(1.0)

    eff_vel = np.maximum(v_s, 1.0)
    ttb_years = d_min / eff_vel
    inv_ttb = 1.0 / np.maximum(ttb_years, 0.05)

    asset_density = compute_local_asset_density(seg_gdf, assets_gdf)
    low_hand_area_km2 = compute_low_hand_area_km2(seg_gdf, flood_gdf)
    uncertainty = pd.Series(np.full(len(seg_gdf), DEFAULT_UNCERTAINTY), index=seg_gdf.index)

    n_inv_ttb = min_max_norm(inv_ttb)
    n_asset_dens = min_max_norm(asset_density)
    n_low_hand = min_max_norm(low_hand_area_km2)
    n_certainty = min_max_norm(1.0 - uncertainty)

    composite_score = (
        0.40 * n_inv_ttb
        + 0.30 * n_asset_dens
        + 0.20 * n_low_hand
        + 0.10 * n_certainty
    )

    is_emergency = (ttb_years <= 1.5) & (mk_p < 0.05)

    seg_gdf["ttb_years"] = np.round(ttb_years, 4)
    seg_gdf["asset_density_local_km2"] = np.round(asset_density, 4)
    seg_gdf["low_hand_area_km2"] = np.round(low_hand_area_km2, 6)
    seg_gdf["uncertainty"] = np.round(uncertainty, 4)
    seg_gdf["composite_risk_score"] = np.round(composite_score, 4)
    seg_gdf["is_pre_monsoon_emergency"] = is_emergency.astype(bool)
    seg_gdf["alert_level"] = np.where(
        seg_gdf["is_pre_monsoon_emergency"],
        "RED_PRE_MONSOON_EMERGENCY",
        np.where(seg_gdf["ttb_years"] <= 3.0, "AMBER_WATCH", "NORMAL"),
    )

    ranked_gdf = seg_gdf.sort_values(
        by=["is_pre_monsoon_emergency", "composite_risk_score", "ttb_years"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    ranked_gdf["priority_rank"] = ranked_gdf.index + 1

    ranked_gdf.to_file(OUT_GEOJSON, driver="GeoJSON")
    ranked_gdf.drop(columns="geometry").to_csv(OUT_CSV, index=False)

    summary = {
        "total_units": int(len(ranked_gdf)),
        "red_pre_monsoon_emergency_count": int(ranked_gdf["is_pre_monsoon_emergency"].sum()),
        "ttb_years_min": round(float(ranked_gdf["ttb_years"].min()), 4),
        "ttb_years_median": round(float(ranked_gdf["ttb_years"].median()), 4),
        "composite_risk_score_max": round(float(ranked_gdf["composite_risk_score"].max()), 4),
        "composite_risk_score_median": round(float(ranked_gdf["composite_risk_score"].median()), 4),
        "top_5_units": ranked_gdf[["priority_rank", "unit_id", "ttb_years", "mk_p_value", "composite_risk_score", "alert_level"]].head(5).to_dict(orient="records"),
        "outputs": {
            "geojson": str(OUT_GEOJSON),
            "csv": str(OUT_CSV),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))




def enrich_osm_exposure(
    risk_geojson="data/cache/risk_ttb/segment_ttb_risk.geojson",
    risk_csv="data/cache/risk_ttb/segment_ttb_risk.csv",
    osm_geojson="data/cache/osm/rural_assets_2km.geojson",
    buffer_m=1500.0,
):
    from pathlib import Path
    import geopandas as gpd
    rp, op = Path(risk_geojson), Path(osm_geojson)
    if not rp.exists() or not op.exists():
        return
    seg, osm = gpd.read_file(rp), gpd.read_file(op)
    seg = seg.set_crs("EPSG:32645") if seg.crs is None else seg.to_crs("EPSG:32645")
    osm = osm.set_crs("EPSG:32645") if osm.crs is None else osm.to_crs("EPSG:32645")
    cat = "asset_category" if "asset_category" in osm.columns else None
    res = osm[osm[cat] == "residential_building"] if cat else osm.iloc[0:0]
    crit = osm[osm[cat].isin(["school", "health_facility"])] if cat else osm.iloc[0:0]
    bufs = seg.geometry.buffer(buffer_m)
    seg["exposed_households"] = [int(res.intersects(b).sum()) for b in bufs]
    seg["critical_facilities"] = [int(crit.intersects(b).sum()) for b in bufs]
    seg.to_file(rp, driver="GeoJSON")
    if Path(risk_csv).exists():
        seg.drop(columns=["geometry"]).to_csv(risk_csv, index=False)
    print(f"Enriched OSM exposure: households={int(seg['exposed_households'].sum())}, facilities={int(seg['critical_facilities'].sum())}")

if __name__ == "__main__":
    main()
    enrich_osm_exposure()
