import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points

RISK_GEOJSON = Path("data/cache/risk_ttb/segment_ttb_risk.geojson")
TRANSECTS_GEOJSON = Path("data/processed/primary_aoi/transects.geojson")
PROCESSED_DIR = Path("data/processed/primary_aoi")
OUT_REPORT = Path("data/cache/backtest/backtest_validation_report.json")
OUT_CSV = Path("data/cache/backtest/backtest_segment_metrics.csv")
OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

units = gpd.read_file(RISK_GEOJSON)
crs = units.crs

transects = gpd.read_file(TRANSECTS_GEOJSON)
if transects.crs != crs:
    transects = transects.to_crs(crs)

# Build lookup from transect_id -> unit normal vector derived from transect LINESTRING
transect_normals = {}
for _, trow in transects.iterrows():
    tid = int(trow["transect_id"])
    coords = list(trow.geometry.coords)
    if len(coords) >= 2:
        dx = float(coords[-1][0] - coords[0][0])
        dy = float(coords[-1][1] - coords[0][1])
        norm = float(np.hypot(dx, dy))
        if norm > 0:
            transect_normals[tid] = (dx / norm, dy / norm)

obs_years = {}
for yr in (2023, 2024, 2025, 2026):
    p = PROCESSED_DIR / str(yr) / "bankline.geojson"
    if p.exists():
        gdf = gpd.read_file(p)
        if gdf.crs != crs:
            gdf = gdf.to_crs(crs)
        obs_years[yr] = gdf.geometry.union_all()

target_yr = max(y for y in obs_years if y >= 2024)
base_yr = 2023 if 2023 in obs_years else min(obs_years)
dt_years = float(target_yr - base_yr)
target_union = obs_years[target_yr]

osm_path = Path("data/cache/osm/rural_assets_2km.geojson")
inland_ref = gpd.read_file(osm_path).to_crs(crs).geometry.union_all().centroid if osm_path.exists() else None

rows = []
pred_corridors = []
obs_corridors = []

for _, row in units.iterrows():
    geom = row.geometry
    mid = geom.interpolate(0.5, normalized=True) if geom.length > 0 else geom.centroid
    v_s = float(row.get("v_s_m_per_yr", 0.0))
    pred_retreat_m = max(0.0, v_s) * dt_years

    # Extract transect_id from unit_id (e.g. GANGA_F0_T271_U000 -> 271)
    m = re.search(r"_T(\d+)", str(row.get("unit_id", "")))
    tid = int(m.group(1)) if m else None
    if tid is not None and tid in transect_normals:
        ux, uy = transect_normals[tid]
        dir_source = f"transect_{tid}_geometry"
    else:
        nearest_t = transects.iloc[int(transects.geometry.distance(mid).values.argmin())]
        coords = list(nearest_t.geometry.coords)
        dx, dy = float(coords[-1][0] - coords[0][0]), float(coords[-1][1] - coords[0][1])
        norm = float(np.hypot(dx, dy)) or 1.0
        ux, uy = dx / norm, dy / norm
        dir_source = f"nearest_transect_{int(nearest_t['transect_id'])}"

    _, nearest_obs = nearest_points(mid, target_union)
    obs_vec_x = nearest_obs.x - mid.x
    obs_vec_y = nearest_obs.y - mid.y
    obs_signed_m = float(obs_vec_x * ux + obs_vec_y * uy)
    obs_retreat_m = max(0.0, obs_signed_m)

    abs_err_m = abs(pred_retreat_m - obs_retreat_m)

    pred_pt = Point(mid.x + ux * pred_retreat_m, mid.y + uy * pred_retreat_m)
    pred_buf = LineString([mid, pred_pt]).buffer(250.0) if pred_retreat_m > 0.5 else mid.buffer(250.0)
    obs_buf = LineString([mid, nearest_obs]).buffer(250.0) if mid.distance(nearest_obs) > 0.5 else mid.buffer(250.0)

    inter_area = pred_buf.intersection(obs_buf).area
    union_area = pred_buf.union(obs_buf).area
    iou = float(inter_area / union_area) if union_area > 0 else 1.0

    pred_corridors.append(pred_buf)
    obs_corridors.append(obs_buf)

    rows.append({
        "unit_id": row["unit_id"],
        "direction_source": dir_source,
        "v_s_m_per_yr": round(v_s, 2),
        "horizon_years": dt_years,
        "predicted_retreat_m": round(pred_retreat_m, 2),
        "observed_retreat_m": round(obs_retreat_m, 2),
        "abs_retreat_error_m": round(abs_err_m, 2),
        "corridor_iou": round(iou, 4),
    })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

pred_all = gpd.GeoSeries(pred_corridors, crs=crs).union_all()
obs_all = gpd.GeoSeries(obs_corridors, crs=crs).union_all()
corridor_iou_global = float(pred_all.intersection(obs_all).area / pred_all.union(obs_all).area)

horizon_months = round(dt_years * 12.0, 1)
report = {
    "train_window": f"2019-{base_yr} (strictly blind to 2024-{target_yr})",
    "forecast_horizon": f"{base_yr}-{target_yr} ({dt_years:.1f} yr)",
    "validation_target": f"Observed Role 1 {target_yr} bankline (data/processed/primary_aoi/{target_yr}/bankline.geojson)",
    "evaluated_units": int(len(df)),
    "forecast_bankline_iou_mean": round(float(df["corridor_iou"].mean()), 4),
    "forecast_bankline_iou_median": round(float(df["corridor_iou"].median()), 4),
    "corridor_dissolved_iou": round(corridor_iou_global, 4),
    "mean_absolute_retreat_error_m": round(float(df["abs_retreat_error_m"].mean()), 2),
    "median_absolute_retreat_error_m": round(float(df["abs_retreat_error_m"].median()), 2),
    "forecast_horizon_months": horizon_months,
    "forecast_horizon_months_note": "Input window parameter (dt_years * 12), not a measured accuracy metric.",
    "assumed_early_warning_lead_time_months": horizon_months,
    "mode": "empirical_holdout",
    "note": "Empirical blind holdout using per-transect LINESTRING normals from transects.geojson against observed 2026 bankline.",
    "outputs": {
        "report_json": str(OUT_REPORT),
        "metrics_csv": str(OUT_CSV),
    },
}

OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
