import numpy as np
import rasterio

with rasterio.open("data/cache/hand/hand.tif") as src:
    data = src.read(1)
    nodata = src.nodata
    print("Nodata value:", nodata)
    print("Total pixels:", data.size)
    print("NaN pixels:", np.isnan(data).sum())

    clean = data[~np.isnan(data)]
    if nodata is not None:
        clean = clean[clean != nodata]

    print("Clean pixel count:", clean.size)

    if clean.size > 0:
        clean_min = clean.min()
        clean_max = clean.max()
        clean_mean = clean.mean()
        print("Clean HAND min:", clean_min)
        print("Clean HAND max:", clean_max)
        print("Clean HAND mean:", clean_mean)
    else:
        print("No clean pixels remain - every pixel is NaN or nodata.")
