import numpy as np
import rasterio

HAND_PATH = "data/cache/hand/hand_cleaned.tif"

with rasterio.open(HAND_PATH) as src:
    hand = src.read(1)
    nodata = src.nodata

hand = np.where(hand == nodata, np.nan, hand)
valid = hand[~np.isnan(hand)]

print("=== HAND Value Percentiles (meters) ===")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  {p:>3}th percentile: {np.percentile(valid, p):.2f} m")

total = valid.size
for t in [1.0, 2.5, 5.0, 10.0]:
    pct = 100 * np.sum(valid <= t) / total
    print(f"HAND <= {t}m: {pct:.2f}% of AOI")
