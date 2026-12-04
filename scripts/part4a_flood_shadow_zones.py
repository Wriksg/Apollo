"""
Part 4a — Flood-Shadow Zone Classification (vectorization only)

Reads the cleaned HAND raster, classifies HAND <= 2.5m as flood-shadow terrain,
vectorizes it, dissolves adjacent fragments, drops small slivers, and writes
a GeoJSON with empty placeholder columns for bank-segment tagging (Stage B,
once Role 1's eroding_segments.geojson exists).

This deliberately does NOT require Role 1's bankline data — that coupling
is what crashed the original single-pass script.
"""

import numpy as np
import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
from shapely.ops import unary_union

# pysheds/np shim not needed here (no pysheds call in this script), but harmless to keep
if not hasattr(np, "in1d"):
    np.in1d = np.isin

HAND_RASTER_PATH = "data/cache/hand/hand_cleaned.tif"
OUTPUT_GEOJSON = "data/cache/flood_shadow/flood_shadow_zones_stage_a.geojson"

HAND_THRESHOLD_M = 2.5
MIN_AREA_M2 = 900  # drop slivers below this

# --- Read HAND raster ---
with rasterio.open(HAND_RASTER_PATH) as src:
    hand = src.read(1)
    transform = src.transform
    crs = src.crs
    nodata = src.nodata

print(f"[Part 4a] Loaded HAND raster: shape={hand.shape}, crs={crs}, nodata={nodata}")

if nodata is not None:
    hand = np.where(hand == nodata, np.nan, hand)

valid_count = np.sum(~np.isnan(hand))
print(f"[Part 4a] Valid (non-nodata) pixels: {valid_count} / {hand.size}")
print(f"[Part 4a] HAND stats -> min: {np.nanmin(hand):.2f}, max: {np.nanmax(hand):.2f}, mean: {np.nanmean(hand):.2f}")

# --- Classify flood-shadow terrain ---
low_hand_mask = (hand <= HAND_THRESHOLD_M) & (~np.isnan(hand))
print(f"[Part 4a] Pixels <= {HAND_THRESHOLD_M}m: {np.sum(low_hand_mask)}")

mask_uint8 = low_hand_mask.astype(np.uint8)

# --- Vectorize ---
polygons = []
for geom, value in shapes(mask_uint8, mask=mask_uint8.astype(bool), transform=transform):
    if value == 1:
        polygons.append(shape(geom))

print(f"[Part 4a] Raw vectorized polygon fragments: {len(polygons)}")

if len(polygons) == 0:
    raise RuntimeError(
        "No flood-shadow polygons produced. Check HAND_THRESHOLD_M, "
        "the input raster path, and whether hand_cleaned.tif has valid data."
    )

# --- Dissolve adjacent fragments ---
dissolved = unary_union(polygons)

# unary_union may return a single Polygon or a MultiPolygon
if dissolved.geom_type == "Polygon":
    dissolved_parts = [dissolved]
else:
    dissolved_parts = list(dissolved.geoms)

print(f"[Part 4a] Polygons after dissolve: {len(dissolved_parts)}")

# --- Build GeoDataFrame, drop slivers ---
gdf = gpd.GeoDataFrame(geometry=dissolved_parts, crs=crs)
gdf["area_m2"] = gdf.geometry.area

before_sliver_drop = len(gdf)
gdf = gdf[gdf["area_m2"] >= MIN_AREA_M2].reset_index(drop=True)
print(f"[Part 4a] Dropped {before_sliver_drop - len(gdf)} slivers < {MIN_AREA_M2} m^2")

# --- Placeholder columns for Stage B tagging (filled once Role 1 delivers banklines) ---
gdf["exposed_segment_id"] = None
gdf["dist_to_bank_m"] = np.nan
gdf["hand_threshold_m"] = HAND_THRESHOLD_M

# --- Write output ---
gdf.to_file(OUTPUT_GEOJSON, driver="GeoJSON")

total_area_km2 = gdf["area_m2"].sum() / 1e6
print(f"[Part 4a] Flood-shadow zones written: {OUTPUT_GEOJSON}")
print(f"[Part 4a] Final polygon count: {len(gdf)}")
print(f"[Part 4a] Total area (km^2): {total_area_km2:.3f}")
print(f"[Part 4a] CRS: {gdf.crs}")
