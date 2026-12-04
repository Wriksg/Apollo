import json
from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiLineString

BANKLINE_PATH = Path("data/cache/bankline/eroding_segments.geojson")
ASSETS_PATH = Path("data/cache/osm/rural_assets_2km.geojson")
OUT_DIR = Path("data/cache/segments_500m")
OUT_GEOJSON = OUT_DIR / "segments_500m.geojson"
OUT_CSV = OUT_DIR / "segments_500m.csv"

SEG_LENGTH_M = 500.0


def split_linestring_by_length(line: LineString, seg_len: float):
    total_len = float(line.length)
    if total_len <= 0:
        return []
    if total_len <= seg_len:
        return [line]

    pieces = []
    start = 0.0
    while start < total_len - 1e-6:
        end = min(start + seg_len, total_len)
        coords = list(line.coords)
        # Sub-segment via linear referencing along densified/interpolated points
        num_steps = max(2, int((end - start) // 10.0) + 2)
        pts = [
            line.interpolate(start + (end - start) * (i / (num_steps - 1)))
            for i in range(num_steps)
        ]
        seg = LineString([(p.x, p.y) for p in pts])
        if seg.length > 1e-6:
            pieces.append(seg)
        start = end
    return pieces


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank_gdf = gpd.read_file(BANKLINE_PATH)
    assets_gdf = gpd.read_file(ASSETS_PATH)

    if bank_gdf.crs != assets_gdf.crs:
        assets_gdf = assets_gdf.to_crs(bank_gdf.crs)

    settlement_road_gdf = assets_gdf[
        assets_gdf["asset_category"].isin(["residential_building", "school", "health_facility", "road"])
    ].copy()

    if settlement_road_gdf.empty:
        raise ValueError("No settlement or road assets found in rural_assets_2km.geojson")

    all_assets_union = settlement_road_gdf.geometry.union_all()

    rows = []
    for idx, row in bank_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        lines = []
        if isinstance(geom, LineString):
            lines = [geom]
        elif isinstance(geom, MultiLineString):
            lines = list(geom.geoms)
        else:
            continue

        sub_idx = 0
        for ln in lines:
            for sub_seg in split_linestring_by_length(ln, SEG_LENGTH_M):
                d_min = float(sub_seg.distance(all_assets_union))
                v_s = float(row.get("v_s_m_per_yr", 0.0) or 0.0)
                raw_mk_p = row.get("mk_p_value")
                mk_p = 1.0 if (raw_mk_p is None or (isinstance(raw_mk_p, float) and raw_mk_p != raw_mk_p)) else float(raw_mk_p)
                rows.append({
                    "unit_id": f"{row['segment_id']}_U{sub_idx:03d}",
                    "parent_segment_id": row["segment_id"],
                    "sub_index": sub_idx,
                    "length_m": round(float(sub_seg.length), 2),
                    "d_min_m": round(d_min, 2),
                    "v_s_m_per_yr": v_s,
                    "mk_p_value": mk_p,
                    "is_eroding": bool(row.get("is_eroding", False)),
                    "source": row.get("source", ""),
                    "geometry": sub_seg,
                })
                sub_idx += 1

    out_gdf = gpd.GeoDataFrame(rows, crs=bank_gdf.crs)
    out_gdf.to_file(OUT_GEOJSON, driver="GeoJSON")
    out_gdf.drop(columns="geometry").to_csv(OUT_CSV, index=False)

    summary = {
        "total_500m_units": int(len(out_gdf)),
        "d_min_m_min": round(float(out_gdf["d_min_m"].min()), 2),
        "d_min_m_median": round(float(out_gdf["d_min_m"].median()), 2),
        "d_min_m_max": round(float(out_gdf["d_min_m"].max()), 2),
        "v_s_m_per_yr_median": round(float(out_gdf["v_s_m_per_yr"].median()), 2),
        "outputs": {
            "geojson": str(OUT_GEOJSON),
            "csv": str(OUT_CSV),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
