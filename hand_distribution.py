import numpy as np
import rasterio

with rasterio.open("data/cache/hand/hand.tif") as src:
    data = src.read(1)
    nodata = src.nodata

    clean = data[~np.isnan(data)]
    if nodata is not None and not np.isnan(nodata):
        clean = clean[clean != nodata]

    print("Total clean pixels:", clean.size)
    print("Pixels > 100m HAND (likely unreachable/bad):", (clean > 100).sum())
    print("Pixels > 20m HAND:", (clean > 20).sum())
    print("Pixels <= 2.5m HAND (flood-shadow range):", (clean <= 2.5).sum())
    if clean.size == 0:
    print("Percentiles: clean array is empty; skipping percentile calculation.")
else:
    print("Percentiles - 50th:", np.percentile(clean, 50))
    print("Percentiles - 95th:", np.percentile(clean, 95))
    print("Percentiles - 99th:", np.percentile(clean, 99))
    print("Percentiles - 99.9th:", np.percentile(clean, 99.9))
