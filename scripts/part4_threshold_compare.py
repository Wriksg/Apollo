"""
Part 4 diagnostic: compare multiple flow-accumulation thresholds for
drainage network extraction, using the ALREADY-COMPUTED flow accumulation
and flow direction rasters from Part 3 (so thresholds match what Part 4
actually sees).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio

# ---- CONFIG ----
ACC_PATH = "data/cache/hand/flow_accumulation.tif"
FDIR_PATH = "data/cache/hand/flow_direction.tif"
OUT_DIR = "data/cache/flood_shadow"
THRESHOLDS = [100, 500, 1000, 2500, 5000, 10000]

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Loading flow accumulation from {ACC_PATH} ...")
with rasterio.open(ACC_PATH) as src:
    acc_arr = src.read(1).astype(np.float64)
    acc_nodata = src.nodata

print(f"Loading flow direction from {FDIR_PATH} ...")
with rasterio.open(FDIR_PATH) as src:
    fdir_arr = src.read(1)

if acc_nodata is not None:
    acc_arr = np.where(acc_arr == acc_nodata, np.nan, acc_arr)

valid = acc_arr[~np.isnan(acc_arr) & (acc_arr > 0)]

# ---- Percentile breakdown ----
print("\n=== Flow Accumulation Percentiles ===")
percentiles = [50, 75, 90, 95, 99, 99.5, 99.9]
for p in percentiles:
    val = np.percentile(valid, p)
    print(f"  {p:>5}th percentile: {val:,.1f} cells")

total_cells = np.sum(~np.isnan(acc_arr))
print(f"\nTotal valid cells in AOI: {total_cells:,}")

# ---- % of AOI flagged as drainage at each threshold ----
print("\n=== % of AOI Flagged as Drainage by Threshold ===")
pct_flagged = {}
for t in THRESHOLDS:
    flagged = np.nansum(acc_arr >= t)
    pct = 100 * flagged / total_cells
    pct_flagged[t] = pct
    print(f"  threshold={t:>6}: {flagged:,.0f} cells flagged  ({pct:.3f}% of AOI)")

# ---- 6-panel comparison image ----
print("\nGenerating 6-panel comparison image...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, t in enumerate(THRESHOLDS):
    mask = np.where(np.isnan(acc_arr), 0, acc_arr >= t)
    axes[i].imshow(mask, cmap="Reds", interpolation="none")
    axes[i].set_title(f"Threshold = {t}  ({pct_flagged[t]:.2f}% flagged)")
    axes[i].axis("off")

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "threshold_compare.png")
plt.savefig(out_path, dpi=150)
print(f"Saved comparison image to {out_path}")

# ---- Diagnostic: bottom-left radiating-fan artifact region ----
print("\n=== Radiating-Fan Artifact Diagnostic (bottom-left region) ===")
try:
    rows, cols = fdir_arr.shape
    region = fdir_arr[int(rows*0.7):rows, 0:int(cols*0.3)]
    unique_vals, counts = np.unique(region, return_counts=True)
    print("Flow direction value distribution in suspect region:")
    for v, c in zip(unique_vals, counts):
        print(f"  dir={v}: {c} cells ({100*c/region.size:.1f}%)")
    dominant_frac = counts.max() / region.size
    if dominant_frac > 0.4:
        print(f"\n  -> {dominant_frac*100:.1f}% of this region drains in a single "
              f"direction. Consistent with an unresolved-flats artifact.")
    else:
        print("\n  -> No single direction dominates heavily; may not be a flats artifact.")
except Exception as e:
    print(f"Could not run artifact diagnostic: {e}")

print("\nDone. Review threshold_compare.png and the percentile/% breakdown above.")
