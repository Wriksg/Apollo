import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points

RISK_GEOJSON = Path("data/cache/risk_ttb/segment_ttb_risk.geojson")
PROCESSED_DIR = Path("data/processed/primary_aoi")
OUT_REPORT = Path("data/cache/backtest/backtest_validation_report.json")
OUT_CSV = Path("data/cache/backtest/backtest_segment_metrics.csv")
OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

units = gpd.read_file(RISK_GEOJSON)
crs = units.crs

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

# Determine inland normal direction using OSM rural assets centroid
osm_path = Path("data/cache/osm/rural_assets_2km.geojson")
if osm_path.exists():
    osm = gpd.read_file(osm_path).to_crs(crs)
    inland_ref = osm.geometry.union_all().centroid
else:
    inland_ref = Point(units.total_bounds[2], units.total_bounds[1])

rows = []
pred_corridors = []
obs_corridors = []

for _, row in units.iterrows():
    geom = row.geometry
    mid = geom.interpolate(0.5, normalized=True) if geom.length > 0 else geom.centroid
    v_s = float(row.get("v_s_m_per_yr", 0.0))
    pred_retreat_m = max(0.0, v_s) * dt_years

    # Unit vector pointing inland toward assets
    dx = inland_ref.x - mid.x
    dy = inland_ref.y - mid.y
    norm = float(np.hypot(dx, dy)) or 1.0
    ux, uy = dx / norm, dy / norm

    # Observed lateral shift from 2023 unit midpoint to nearest point on target_yr bankline
    _, nearest_obs = nearest_points(mid, target_union)
    obs_vec_x = nearest_obs.x - mid.x
    obs_vec_y = nearest_obs.y - mid.y
    obs_signed_m = float(obs_vec_x * ux + obs_vec_y * uy)
    obs_retreat_m = max(0.0, obs_signed_m)

    abs_err_m = abs(pred_retreat_m - obs_retreat_m)

    # Local 250m buffer corridor IoU around predicted vs observed bank position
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
        "v_s_m_per_yr": round(v_s, 2),
        "horizon_years": dt_years,
        "predicted_retreat_m": round(pred_retreat_m, 2),
        "observed_retreat_m": round(obs_retreat_m, 2),
        "abs_retreat_error_m": round(abs_err_m, 2),
        "corridor_iou": round(iou, 4),
    })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

# Corridor-wide dissolved IoU
pred_all = gpd.GeoSeries(pred_corridors, crs=crs).union_all()
obs_all = gpd.GeoSeries(obs_corridors, crs=crs).union_all()
corridor_iou_global = float(pred_all.intersection(obs_all).area / pred_all.union(obs_all).area)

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
    "assumed_early_warning_lead_time_months": round(dt_years * 12.0, 1),
    "mode": "empirical_holdout",
    "note": f"Empirical blind holdout comparing 2019-{base_yr} Sen's slope extrapolation against observed {target_yr} Sentinel-2/SAR bankline.",
    "outputs": {
        "report_json": str(OUT_REPORT),
        "metrics_csv": str(OUT_CSV),
    },
}

OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
