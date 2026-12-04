import numpy as np
if not hasattr(np, "in1d"):
    np.in1d = np.isin  # compatibility shim for pysheds on NumPy 2.x

from pysheds.grid import Grid

CONDITIONED_PATH = "data/cache/fabdem/fabdem_conditioned.tif"
import os
OUT_DIR = "data/cache/hand"
os.makedirs(OUT_DIR, exist_ok=True)

grid = Grid.from_raster(CONDITIONED_PATH)
dem = grid.read_raster(CONDITIONED_PATH)

# D8 flow direction
fdir = grid.flowdir(dem)
grid.to_raster(fdir, f"{OUT_DIR}/flow_direction.tif")
print("Flow direction saved.")

# Flow accumulation
acc = grid.accumulation(fdir)
grid.to_raster(acc, f"{OUT_DIR}/flow_accumulation.tif")
print("Flow accumulation saved.")

# Define the drainage network: cells with accumulation above a threshold
# Corrected from 100 -> 2500 based on threshold-comparison diagnostic:
# threshold=100 flagged 5.46% of the AOI as "drainage" (dense hillslope
# noise matching nearly the whole dendritic pattern); 2500 is the first
# threshold that isolates just the real meander-belt channel seen in the
# hillshade, with the bottom-left flow-direction artifact also absent.
THRESHOLD = 2500
drainage_mask = acc > THRESHOLD

# Compute HAND: height above nearest drainage cell
hand = grid.compute_hand(fdir, dem, drainage_mask)
grid.to_raster(hand, f"{OUT_DIR}/hand.tif")
print("HAND raster saved.")

# Quick stats
hand_data = np.array(hand)
finite_mask = np.isfinite(hand_data)
if grid.nodata is not None and np.isfinite(grid.nodata):
    finite_mask = finite_mask & (hand_data != grid.nodata)
valid = hand_data[finite_mask]
if valid.size == 0:
    print("HAND stats: no finite valid cells found.")
else:
    print(f"HAND min: {valid.min():.2f}, max: {valid.max():.2f}, mean: {valid.mean():.2f}")
    print(f"Pixels with HAND <= 2.5m (flood-shadow candidates): {(valid <= 2.5).sum()} out of {valid.size}")
