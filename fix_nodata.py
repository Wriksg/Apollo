import rasterio
import shutil

SRC_PATH = "data/cache/fabdem/raw/fabdem_aoi.tif"
BACKUP_PATH = "data/cache/fabdem/raw/fabdem_aoi_original.tif"
FIXED_PATH = "data/cache/fabdem/raw/fabdem_aoi_nodata_fixed.tif"

# keep an untouched backup just in case
shutil.copy(SRC_PATH, BACKUP_PATH)

with rasterio.open(SRC_PATH) as src:
    data = src.read()
    meta = src.meta.copy()
    meta.update({"nodata": -9999})

    with rasterio.open(FIXED_PATH, "w", **meta) as dest:
        dest.write(data)

print(f"Fixed file (nodata=-9999) saved to {FIXED_PATH}")
