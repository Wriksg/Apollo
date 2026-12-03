import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
import glob
import os

# ---- EDIT THESE to match the AOI locked with Role 1 ----
AOI_MIN_LON = 87.90
AOI_MIN_LAT = 25.00
AOI_MAX_LON = 88.05
AOI_MAX_LAT = 25.15
TARGET_CRS = "EPSG:32645"  # UTM 45N - adjust to match Role 1's output CRS
# ----------------------------------------------------------

raw_dir = "data/cache/fabdem/raw"
out_dir = "data/cache/fabdem"
os.makedirs(out_dir, exist_ok=True)

tile_paths = glob.glob(os.path.join(raw_dir, "*.tif"))
print(f"Found {len(tile_paths)} FABDEM tiles")

src_files = [rasterio.open(p) for p in tile_paths]
mosaic, out_transform = merge(src_files)

out_meta = src_files[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_transform
})

merged_path = os.path.join(out_dir, "fabdem_merged_wgs84.tif")
with rasterio.open(merged_path, "w", **out_meta) as dest:
    dest.write(mosaic)

for f in src_files:
    f.close()

print(f"Merged tile saved to {merged_path}")

# Clip to AOI bbox and reproject
with rasterio.open(merged_path) as src:
    bbox_geom = [{
        "type": "Polygon",
        "coordinates": [[
            [AOI_MIN_LON, AOI_MIN_LAT],
            [AOI_MAX_LON, AOI_MIN_LAT],
            [AOI_MAX_LON, AOI_MAX_LAT],
            [AOI_MIN_LON, AOI_MAX_LAT],
            [AOI_MIN_LON, AOI_MIN_LAT]
        ]]
    }]
    clipped, clip_transform = mask(src, bbox_geom, crop=True)
    clip_meta = src.meta.copy()
    clip_meta.update({
        "height": clipped.shape[1],
        "width": clipped.shape[2],
        "transform": clip_transform
    })

    clipped_path = os.path.join(out_dir, "fabdem_clipped_wgs84.tif")
    with rasterio.open(clipped_path, "w", **clip_meta) as dest:
        dest.write(clipped)

print(f"Clipped to AOI, saved to {clipped_path}")

# Reproject to target CRS (to match Role 1's raster grid)
with rasterio.open(clipped_path) as src:
    transform, width, height = calculate_default_transform(
        src.crs, TARGET_CRS, src.width, src.height, *src.bounds
    )
    meta = src.meta.copy()
    meta.update({
        "crs": TARGET_CRS,
        "transform": transform,
        "width": width,
        "height": height
    })

    final_path = os.path.join(out_dir, "fabdem_aoi_final.tif")
    with rasterio.open(final_path, "w", **meta) as dest:
        for i in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, i),
                destination=rasterio.band(dest, i),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=TARGET_CRS,
                resampling=Resampling.bilinear
            )

print(f"Final AOI FABDEM ready at: {final_path}")
