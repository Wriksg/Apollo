"""
Visual validation — drainage network + flood-shadow zones sanity check.

Produces a single PNG with three panels:
  1. Hillshade of the conditioned FABDEM (terrain context)
  2. Flow accumulation, log-scaled (does the drainage network trace the real river?)
  3. Hillshade + flood-shadow polygons overlaid (does 195.9 km^2 look plausible?)

Run from project root:
    python scripts/part4_visual_check.py

Output:
    data/cache/flood_shadow/visual_check.png
"""

import numpy as np
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

if not hasattr(np, "in1d"):
    np.in1d = np.isin

FABDEM_PATH = "data/cache/fabdem/fabdem_conditioned.tif"
FLOW_ACC_PATH = "data/cache/hand/flow_accumulation.tif"
FLOOD_SHADOW_PATH = "data/cache/flood_shadow/flood_shadow_zones.geojson"
OUTPUT_PNG = "data/cache/flood_shadow/visual_check.png"

DRAINAGE_THRESHOLD = 2500  # strict > threshold matching compute_hand.py


def hillshade(elevation, azimuth=315, angle_altitude=45):
    az_rad = np.radians(360.0 - azimuth)
    alt_rad = np.radians(angle_altitude)

    x, y = np.gradient(elevation)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(x * x + y * y))
    aspect = np.arctan2(-x, y)

    shaded = np.sin(alt_rad) * np.sin(slope) + np.cos(alt_rad) * np.cos(slope) * np.cos(
        (az_rad - np.pi / 2.0) - aspect
    )
    return (shaded + 1) / 2  # normalize to 0-1


# --- Load FABDEM for hillshade ---
with rasterio.open(FABDEM_PATH) as src:
    dem = src.read(1).astype(float)
    dem_nodata = src.nodata
    extent = rasterio.plot.plotting_extent(src) if hasattr(rasterio, "plot") else None
    bounds = src.bounds

if dem_nodata is not None:
    dem = np.where(dem == dem_nodata, np.nan, dem)

hs = hillshade(np.nan_to_num(dem, nan=np.nanmean(dem)))

# --- Load flow accumulation ---
with rasterio.open(FLOW_ACC_PATH) as src:
    flow_acc = src.read(1).astype(float)
    flow_acc_nodata = src.nodata

if flow_acc_nodata is not None:
    flow_acc = np.where(flow_acc == flow_acc_nodata, np.nan, flow_acc)

flow_acc_plot = np.where(flow_acc > 0, flow_acc, np.nan)

# --- Load flood-shadow polygons ---
flood_shadow = gpd.read_file(FLOOD_SHADOW_PATH)

# --- Plot extent (left, right, bottom, top) ---
plot_extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)

fig, axes = plt.subplots(1, 3, figsize=(21, 7))

# Panel 1: Hillshade
axes[0].imshow(hs, cmap="gray", extent=plot_extent)
axes[0].set_title("Hillshade (conditioned FABDEM)")
axes[0].set_xlabel("Easting (m)")
axes[0].set_ylabel("Northing (m)")

# Panel 2: Flow accumulation (log scale) + threshold contour
axes[1].imshow(hs, cmap="gray", extent=plot_extent, alpha=0.5)
im = axes[1].imshow(
    flow_acc_plot,
    cmap="Blues",
    extent=plot_extent,
    norm=LogNorm(vmin=1, vmax=np.nanmax(flow_acc_plot)),
    alpha=0.8,
)
axes[1].set_title(f"Flow accumulation (log scale)\nThreshold > {DRAINAGE_THRESHOLD} cells (strictly greater than {DRAINAGE_THRESHOLD})")
axes[1].set_xlabel("Easting (m)")
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Upstream cells")

# Overlay just the thresholded drainage network in red for direct comparison
drainage_network = np.where(flow_acc > DRAINAGE_THRESHOLD, 1, np.nan)
axes[1].imshow(drainage_network, cmap="autumn", extent=plot_extent, alpha=0.6)

# Panel 3: Hillshade + flood-shadow zones
axes[2].imshow(hs, cmap="gray", extent=plot_extent)
flood_shadow.plot(ax=axes[2], color="red", alpha=0.5, edgecolor="darkred", linewidth=0.5)
axes[2].set_title(f"Flood-shadow zones overlay\n{len(flood_shadow)} polygons, {flood_shadow.geometry.area.sum()/1e6:.1f} km^2")
axes[2].set_xlabel("Easting (m)")

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"[Visual Check] Saved: {OUTPUT_PNG}")
print(f"[Visual Check] Flow accumulation max: {np.nanmax(flow_acc):.0f} cells")
print(f"[Visual Check] Pixels at/above threshold ({DRAINAGE_THRESHOLD}): {np.sum(flow_acc >= DRAINAGE_THRESHOLD)}")
print("[Visual Check] Open the PNG and check panel 2: does the red drainage network")
print("               look like a continuous, realistic river channel (and tributaries),")
print("               or does it look noisy/speckled/disconnected?")
