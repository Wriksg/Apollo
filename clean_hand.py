import numpy as np
import rasterio

SRC_PATH = "data/cache/hand/hand.tif"
DST_PATH = "data/cache/hand/hand_cleaned.tif"
CUTOFF = 50  # meters - anything above this in a floodplain is an unreachable-cell artifact

with rasterio.open(SRC_PATH) as src:
    data = src.read(1)
    meta = src.meta.copy()
    nodata_val = -9999.0

    # Mask NaNs and absurd outliers as nodata
    mask = np.isnan(data) | (data > CUTOFF)
    data[mask] = nodata_val

    meta.update({"nodata": nodata_val, "dtype": "float32"})
    data = data.astype("float32")

    with rasterio.open(DST_PATH, "w", **meta) as dest:
        dest.write(data, 1)

valid = data[data != nodata_val]
print(f"Cleaned HAND saved to {DST_PATH}")
print(f"Masked out {mask.sum()} pixels as nodata")
print(f"Remaining valid pixels: {valid.size}")
print(f"Min: {valid.min():.2f}, Max: {valid.max():.2f}, Mean: {valid.mean():.2f}")
