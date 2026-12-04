"""
make_synthetic_eroding_segments.py

PURPOSE: Unblock Part 4 (flood-shadow zones) testing while Role 1's real
eroding_segments.geojson handoff is still pending.

This is clearly a TEST FIXTURE, not real data. It fabricates eroding
bankline transects along the main river channel so you can confirm the
corrected HAND pipeline (threshold=2500) now produces sane flood-shadow
coverage (expect well under the old 74%, roughly in the 30-50% range).

DO NOT use this output in the actual pitch/demo — swap it for Role 1's
real file the moment it lands, and rerun part4_flood_shadow.py.

Usage:
    python make_synthetic_eroding_segments.py

Requires: geopandas, shapely, rasterio, numpy
"""

import numpy as np
import geopandas as gpd
import rasterio
from shapely.geometry import LineString, Point
from pathlib import Path

# ---- CONFIG: adjust to match your actual AOI/CRS ----
HAND_RASTER_PATH = "data/cache/hand/hand_cleaned.tif" # used only to get CRS + extent + a water-adjacent seed
OUT_PATH = "data/cache/bankline/eroding_segments.geojson"
N_SEGMENTS = 40            # number of 500m segments to synthesize along the channel
SEGMENT_LENGTH_M = 500
SEED = 42

rng = np.random.default_rng(SEED)


def main():
    out_dir = Path(OUT_PATH).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(HAND_RASTER_PATH).exists():
        raise FileNotFoundError(
            f"Can't find {HAND_RASTER_PATH}. Point HAND_RASTER_PATH at your "
            "actual hand_cleaned.tif so this script can grab the right CRS/extent."
        )

    with rasterio.open(HAND_RASTER_PATH) as src:
        crs = src.crs
        bounds = src.bounds  # left, bottom, right, top
        hand = src.read(1)
        transform = src.transform
        nodata = src.nodata

    # Find low-HAND cells (likely near-channel) to anchor a plausible fake bankline through
    valid = hand.copy()
    if nodata is not None:
        valid[hand == nodata] = np.nan
    low_hand_idx = np.argwhere((valid >= 0) & (valid <= 1.0))

    if len(low_hand_idx) < N_SEGMENTS:
        raise RuntimeError(
            "Not enough low-HAND cells found to anchor a synthetic channel line. "
            "Check hand_cleaned.tif looks sane (min/median as expected)."
        )

    # Sample a roughly-ordered subset of low-HAND points to approximate a channel path
    sample_idx = rng.choice(len(low_hand_idx), size=min(500, len(low_hand_idx)), replace=False)
    pts = low_hand_idx[sample_idx]
    rows, cols = pts[:, 0], pts[:, 1]
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    xs, ys = np.array(xs), np.array(ys)

    # Sort roughly by x (crude but fine for a test fixture) to get a channel-ish ordering
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]

    # Build N_SEGMENTS evenly-spaced points along this ordering, then pair consecutive
    # points into short LineStrings representing 500m bank segments
    idxs = np.linspace(0, len(xs) - 2, N_SEGMENTS).astype(int)

    records = []
    for i, idx in enumerate(idxs):
        import math
        angle = float(rng.uniform(0, 2 * math.pi))
        p1 = (float(xs[idx]), float(ys[idx]))
        p2 = (p1[0] + SEGMENT_LENGTH_M * math.cos(angle), p1[1] + SEGMENT_LENGTH_M * math.sin(angle))
        line = LineString([p1, p2])

        # Fabricate plausible retreat velocity (m/yr) and Mann-Kendall p-value.
        # Mix of "clearly eroding" and "not significant" segments so downstream
        # TTB/Red-flag logic has something to differentiate.
        is_eroding = rng.random() < 0.55
        v_s = float(rng.uniform(8, 60)) if is_eroding else float(rng.uniform(0.1, 3))
        p_value = float(rng.uniform(0.001, 0.04)) if is_eroding else float(rng.uniform(0.06, 0.5))

        records.append({
            "segment_id": f"SYN_{i:03d}",
            "v_s_m_per_yr": round(v_s, 2),
            "mk_p_value": round(p_value, 4),
            "is_eroding": bool(is_eroding and p_value < 0.05),
            "source": "SYNTHETIC_TEST_FIXTURE",  # flag clearly as fake
            "geometry": line,
        })

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    gdf.to_file(OUT_PATH, driver="GeoJSON")

    n_eroding = gdf["is_eroding"].sum()
    print(f"Wrote {len(gdf)} synthetic segments to {OUT_PATH}")
    print(f"  -> {n_eroding}/{len(gdf)} flagged is_eroding=True (p<0.05 and v_s sampled high)")
    print("  -> source field = SYNTHETIC_TEST_FIXTURE; do not use in final demo/pitch")


if __name__ == "__main__":
    main()