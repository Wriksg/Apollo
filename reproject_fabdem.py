import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

# Expected input produced by fix_nodata.py (from raw/fabdem_aoi.tif, EPSG:4326 clipped AOI)
SRC_PATH = "data/cache/fabdem/raw/fabdem_aoi_nodata_fixed.tif"
DST_PATH = "data/cache/fabdem/fabdem_aoi_final.tif"
TARGET_CRS = "EPSG:32645"

with rasterio.open(SRC_PATH) as src:
    nodata_val = src.nodata
    transform, width, height = calculate_default_transform(
        src.crs, TARGET_CRS, src.width, src.height, *src.bounds
    )
    meta = src.meta.copy()
    meta.update({
        "crs": TARGET_CRS,
        "transform": transform,
        "width": width,
        "height": height,
        "nodata": nodata_val
    })

    with rasterio.open(DST_PATH, "w", **meta) as dest:
        for i in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, i),
                destination=rasterio.band(dest, i),
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=nodata_val,
                dst_transform=transform,
                dst_crs=TARGET_CRS,
                dst_nodata=nodata_val,
                resampling=Resampling.bilinear
            )

print(f"Reprojected FABDEM (nodata preserved) saved to {DST_PATH}")
