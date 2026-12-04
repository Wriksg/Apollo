# Part 5 — Critical Rural Asset Inventory (OSM)

## Overview
Queries OpenStreetMap via the Overpass API for rural infrastructure within **2,000 m** of the river corridor (`data/cache/bankline/eroding_segments.geojson`), clipped to the 2 km buffer in `EPSG:32645` (UTM Zone 45N) for offline reuse.

## Cached Files
- `overpass_raw_2km.json`: Raw JSON response returned by Overpass for the bounding box around the 2 km bankline buffer.
- `rural_assets_2km.geojson`: Filtered and buffer-clipped GeoJSON (`EPSG:32645`) containing roads, residential buildings, schools (`amenity=school`), and health facilities (`amenity=clinic` or `hospital`), along with `asset_density_per_km2`.
- `asset_density_summary.json`: Summary metrics including buffer area (`km²`), total asset count, overall `asset_density_per_km2`, and counts by `asset_category`.

## Asset Density Definition
- `buffer_area_km2`: Area of the 2,000 m unioned bankline buffer in `EPSG:32645` (`area / 1e6`).
- `asset_density_per_km2`: `total_assets_within_2km / buffer_area_km2`.
