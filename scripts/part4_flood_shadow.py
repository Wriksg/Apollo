import numpy as np
import rasterio
from rasterio.features import shapes, geometry_mask
from scipy.ndimage import binary_dilation
import geopandas as gpd
from shapely.geometry import shape

HAND_RASTER_PATH = "data/cache/hand/hand_cleaned.tif"
ERODING_BANKLINES_PATH = "data/cache/bankline/eroding_segments.geojson"
OUTPUT_GEOJSON = "data/cache/flood_shadow/flood_shadow_zones.geojson"

HAND_THRESHOLD_M = 2.5
ADJACENCY_BUFFER_M = 300

with rasterio.open(HAND_RASTER_PATH) as src:
    hand = src.read(1)
    transform = src.transform
    crs = src.crs
    nodata = src.nodata

hand = np.where(hand == nodata, np.nan, hand)
low_hand_mask = (hand <= HAND_THRESHOLD_M) & (~np.isnan(hand))

eroding_banks = gpd.read_file(ERODING_BANKLINES_PATH)
if eroding_banks.crs != crs:
    eroding_banks = eroding_banks.to_crs(crs)

eroding_buffer = eroding_banks.buffer(ADJACENCY_BUFFER_M).union_all()

adjacency_mask = geometry_mask(
    [eroding_buffer],
    out_shape=hand.shape,
    transform=transform,
    invert=True
)

eligible_mask = low_hand_mask & adjacency_mask
dilated = binary_dilation(eligible_mask, iterations=1)
flood_shadow_mask = dilated & eligible_mask

mask_uint8 = flood_shadow_mask.astype(np.uint8)
polygons = []
for geom, value in shapes(mask_uint8, mask=mask_uint8.astype(bool), transform=transform):
    if value == 1:
        polygons.append(shape(geom))

gdf = gpd.GeoDataFrame(geometry=polygons, crs=crs)
gdf = gdf.to_crs(eroding_banks.crs)

cols = ["geometry", "segment_id"] if "segment_id" in eroding_banks.columns else ["geometry"]
tagged = gpd.sjoin_nearest(gdf, eroding_banks[cols], how="left", distance_col="dist_to_bank_m")
tagged = tagged.sort_values("dist_to_bank_m").drop_duplicates(subset="geometry")

tagged["area_m2"] = tagged.geometry.area
tagged["hand_threshold_m"] = HAND_THRESHOLD_M

tagged.to_file(OUTPUT_GEOJSON, driver="GeoJSON")

print(f"[Part 4] Flood-shadow zones written: {OUTPUT_GEOJSON}")
print(f"[Part 4] Total zones: {len(tagged)}")
print(f"[Part 4] Total area (km^2): {tagged['area_m2'].sum() / 1e6:.3f}")
