import json
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from scipy.ndimage import binary_closing, label
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "data" / "ml"

AOIS = ["primary_aoi", "secondary_aoi"]
AOI_HALF_LEN_M = {
    "primary_aoi": 1100.0,
    "secondary_aoi": 2000.0,
}
ALLOWED_YEARS = [2019, 2020, 2021, 2022, 2023]
FORBIDDEN_YEARS = {"2024", "2025", "2026"}

PATCH_SIZE = 128
STRIDE = 64
MACRO_BLOCK = 256
VAL_FRACTION = 0.20
MIN_POS_PIXELS = 32          # >= 0.20% of 128x128 patch
MAX_IGNORE_FRAC = 0.20       # drop tiles with >20% NaN/ambiguous pixels
T1_LAND_MAX = 0.30           # confident land at t1
T2_WATER_MIN = 0.70          # confident main-channel water at t2
FLAG_RATIO_THRESH = 3.0      # >3x transect-validated retreat triggers multi-year persistence check
SEED = 42


def assert_no_future_leak(path: Path) -> None:
    parts = set(path.parts)
    leaked = parts.intersection(FORBIDDEN_YEARS)
    assert not leaked, f"TEMPORAL LEAKAGE BLOCKED: {path} touches forbidden year(s) {leaked}"


def load_band(aoi: str, year: int, filename: str) -> np.ndarray:
    assert year in ALLOWED_YEARS, f"Year {year} not in ALLOWED_YEARS {ALLOWED_YEARS}"
    p = PROCESSED_DIR / aoi / str(year) / filename
    assert_no_future_leak(p)
    assert p.exists(), f"Missing required raster: {p}"
    with rasterio.open(p) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None and not np.isnan(nodata):
        arr = np.where(np.isclose(arr, nodata), np.nan, arr)
    return arr


def main_channel_water_mask(conf: np.ndarray, thresh: float = T2_WATER_MIN) -> np.ndarray:
    """Keep largest connected water component (matching Part 5 channel isolation) to exclude inland ponds."""
    valid = ~np.isnan(conf)
    raw_water = valid & (conf >= thresh)
    closed = binary_closing(raw_water, structure=np.ones((3, 3), dtype=bool))
    labeled, num = label(closed)
    if num == 0:
        return np.zeros_like(raw_water, dtype=bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_id = int(np.argmax(counts))
    return labeled == largest_id


def build_year_stack(aoi: str, year: int) -> dict:
    mndwi = load_band(aoi, year, "mndwi.tif")
    ndvi = load_band(aoi, year, "ndvi.tif")
    vv = load_band(aoi, year, "s1_vv_clean.tif")
    conf = load_band(aoi, year, "fused_water_confidence.tif")
    b11 = load_band(aoi, year, "s2_B11_clean.tif")

    mndwi_norm = np.clip(mndwi, -1.0, 1.0)
    ndvi_norm = np.clip(ndvi, -1.0, 1.0)
    vv_norm = np.clip((vv + 15.0) / 15.0, -1.0, 1.0)

    valid = ~(np.isnan(mndwi_norm) | np.isnan(ndvi_norm) | np.isnan(vv_norm) | np.isnan(conf))
    ch_water = main_channel_water_mask(conf, thresh=T2_WATER_MIN)

    return {
        "mndwi": mndwi_norm,
        "ndvi": ndvi_norm,
        "vv": vv_norm,
        "conf": conf,
        "b11": b11,
        "valid": valid,
        "main_water": ch_water,
    }


def compute_change_mask(
    s1: dict,
    s2: dict,
    subsequent_stacks: list[dict] | None = None,
) -> np.ndarray:
    """
    0   = high-confidence stable (persistent land or persistent water)
    1   = high-confidence bank erosion (confident land at t1 -> confident main-channel water at t2,
          optionally requiring main-channel water persistence across all subsequent years <= 2023)
    255 = ignore (NaN/nodata, ambiguous 0.30..0.70 transition zone, accretion, or unconfirmed flood spike)
    """
    both_valid = s1["valid"] & s2["valid"]
    c1, c2 = s1["conf"], s2["conf"]

    erosion = both_valid & (c1 <= T1_LAND_MAX) & s2["main_water"]
    if subsequent_stacks:
        for s_next in subsequent_stacks:
            erosion = erosion & s_next["valid"] & s_next["main_water"]

    stable_land = both_valid & (c1 <= T1_LAND_MAX) & (c2 <= T1_LAND_MAX)
    stable_water = both_valid & (c1 >= T2_WATER_MIN) & (c2 >= T2_WATER_MIN)

    mask = np.full(c1.shape, 255, dtype=np.uint8)
    mask[stable_land | stable_water] = 0
    mask[erosion] = 1
    return mask


def assign_spatial_val_blocks(shape: tuple[int, int], rng: np.random.Generator) -> set[tuple[int, int]]:
    h, w = shape
    n_by = h // MACRO_BLOCK
    n_bx = w // MACRO_BLOCK
    blocks = [(by, bx) for by in range(n_by) for bx in range(n_bx)]
    n_val = max(1, int(round(len(blocks) * VAL_FRACTION)))
    chosen_idx = rng.choice(len(blocks), size=n_val, replace=False)
    return {blocks[int(i)] for i in chosen_idx}


def tile_split_for_patch(y0: int, x0: int, val_blocks: set[tuple[int, int]]) -> str:
    y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE
    by_set = {y0 // MACRO_BLOCK, (y1 - 1) // MACRO_BLOCK}
    bx_set = {x0 // MACRO_BLOCK, (x1 - 1) // MACRO_BLOCK}
    touched = {(by, bx) for by in by_set for bx in bx_set}
    in_val = [b in val_blocks for b in touched]
    if all(in_val):
        return "val"
    if not any(in_val):
        return "train"
    return "buffer"


def classify_patch_against_transects(
    aoi: str,
    y0: int,
    x0: int,
    pos_px: int,
    dt: int,
    transform,
    px_size_m: float,
    tx: np.ndarray,
    ty: np.ndarray,
    tslope: np.ndarray,
) -> tuple[str, float]:
    ul_x, ul_y = xy(transform, y0, x0, offset="ul")
    lr_x, lr_y = xy(transform, y0 + PATCH_SIZE, x0 + PATCH_SIZE, offset="ul")
    min_x, max_x = min(ul_x, lr_x), max(ul_x, lr_x)
    min_y, max_y = min(ul_y, lr_y), max(ul_y, lr_y)
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)

    in_box = (tx >= min_x) & (tx <= max_x) & (ty >= min_y) & (ty <= max_y)
    if np.any(in_box):
        matched_slopes = tslope[in_box]
    else:
        dists = np.hypot(tx - cx, ty - cy)
        nn = int(np.argmin(dists))
        if dists[nn] > AOI_HALF_LEN_M[aoi]:
            return "UNVALIDATED", np.nan
        matched_slopes = np.array([tslope[nn]])

    finite_slopes = matched_slopes[np.isfinite(matched_slopes)]
    if finite_slopes.size == 0:
        return "UNVALIDATED", np.nan

    implied_retreat_m = (pos_px * (px_size_m ** 2)) / (PATCH_SIZE * px_size_m)
    max_val_rate = float(np.max(np.maximum(finite_slopes, 0.0)))
    expected_retreat_m = max(max_val_rate * dt, px_size_m)
    ratio = implied_retreat_m / expected_retreat_m
    if ratio > FLAG_RATIO_THRESH:
        return "FLAGGED", float(ratio)
    return "CLEAN", float(ratio)


def is_unvalidated_location_fail_both(
    aoi: str,
    y0: int,
    x0: int,
    pair_list: list[tuple[int, int]],
    stacks: dict[int, dict],
    banklines_19_23: dict[int, gpd.GeoDataFrame],
    transform,
) -> bool:
    """
    Returns True if an UNVALIDATED location fails BOTH physical consistency checks across 2019-2023:
      1. B11 moves toward water (any pair drop <= -150 and median pair dB11 < 0)
      2. A bankline fragment appears within 200m of the patch bbox in any year (2019-2023)
    """
    ul_x, ul_y = xy(transform, y0, x0, offset="ul")
    lr_x, lr_y = xy(transform, y0 + PATCH_SIZE, x0 + PATCH_SIZE, offset="ul")
    win_poly = box(min(ul_x, lr_x), min(ul_y, lr_y), max(ul_x, lr_x), max(ul_y, lr_y))

    b11_yr = {
        yr: float(np.nanmean(stacks[yr]["b11"][y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]))
        for yr in ALLOWED_YEARS
    }
    pair_drops = [b11_yr[t2] - b11_yr[t1] for t1, t2 in pair_list]
    b11_moves_to_water = any(d <= -150.0 for d in pair_drops) and (float(np.median(pair_drops)) < 0.0)

    min_bl_dist = min(
        float(banklines_19_23[yr].geometry.distance(win_poly).min())
        for yr in ALLOWED_YEARS
        if len(banklines_19_23[yr]) > 0
    )
    bank_within_200m = min_bl_dist <= 200.0

    return (not b11_moves_to_water) and (not bank_within_200m)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    year_pairs = list(combinations(ALLOWED_YEARS, 2))
    assert all(y1 < y2 and y2 <= 2023 for y1, y2 in year_pairs)

    pools = {
        "train": {"pos": [], "neg": []},
        "val": {"pos": [], "neg": []},
    }
    manifest_pairs = []
    val_block_map = {}
    cv_records = []
    excluded_fail_both_locs = []

    for aoi in AOIS:
        stacks = {yr: build_year_stack(aoi, yr) for yr in ALLOWED_YEARS}
        ref_shape = stacks[ALLOWED_YEARS[0]]["conf"].shape
        val_blocks = assign_spatial_val_blocks(ref_shape, rng)
        val_block_map[aoi] = sorted([list(b) for b in val_blocks])

        ref_tif = PROCESSED_DIR / aoi / str(ALLOWED_YEARS[0]) / "fused_water_confidence.tif"
        assert_no_future_leak(ref_tif)
        with rasterio.open(ref_tif) as src:
            transform = src.transform
            px_size_m = float(abs(transform.a))

        banklines_19_23 = {}
        for yr in ALLOWED_YEARS:
            bl_path = PROCESSED_DIR / aoi / str(yr) / "bankline.geojson"
            assert_no_future_leak(bl_path)
            gdf = gpd.read_file(bl_path)
            if gdf.crs is not None and gdf.crs.is_geographic:
                gdf = gdf.to_crs("EPSG:32645")
            banklines_19_23[yr] = gdf

        df_tr = pd.read_csv(PROCESSED_DIR / aoi / "transect_trends.csv")
        tx = df_tr["baseline_x"].to_numpy(dtype=np.float64)
        ty = df_tr["baseline_y"].to_numpy(dtype=np.float64)
        tslope = df_tr["sens_slope_m_per_yr"].to_numpy(dtype=np.float64)

        # Pass 1: collect candidate tiles and identify UNVALIDATED locations to test consistency
        candidates = []
        unval_pairs_by_loc: dict[tuple[int, int], list[tuple[int, int]]] = {}

        for y1, y2 in year_pairs:
            s1, s2 = stacks[y1], stacks[y2]
            assert s1["conf"].shape == s2["conf"].shape == ref_shape
            dt = y2 - y1

            mask_base = compute_change_mask(s1, s2, subsequent_stacks=None)
            subsequent_years = [yr for yr in ALLOWED_YEARS if yr > y2]
            mask_persist = (
                compute_change_mask(s1, s2, subsequent_stacks=[stacks[yr] for yr in subsequent_years])
                if subsequent_years
                else mask_base
            )

            x_full = np.stack(
                [s1["mndwi"], s1["ndvi"], s1["vv"], s2["mndwi"], s2["ndvi"], s2["vv"]],
                axis=0,
            ).astype(np.float32)
            x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)

            h, w = ref_shape
            for y0 in range(0, h - PATCH_SIZE + 1, STRIDE):
                for x0 in range(0, w - PATCH_SIZE + 1, STRIDE):
                    split = tile_split_for_patch(y0, x0, val_blocks)
                    if split == "buffer":
                        continue

                    m_patch = mask_base[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].copy()
                    if float((m_patch == 255).mean()) > MAX_IGNORE_FRAC:
                        continue

                    pos_px = int((m_patch == 1).sum())
                    x_patch = x_full[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]

                    if pos_px >= MIN_POS_PIXELS:
                        status, _ = classify_patch_against_transects(
                            aoi, y0, x0, pos_px, dt, transform, px_size_m, tx, ty, tslope
                        )
                        if status == "FLAGGED":
                            m_patch = mask_persist[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].copy()
                            if float((m_patch == 255).mean()) > MAX_IGNORE_FRAC:
                                continue
                            pos_px = int((m_patch == 1).sum())
                            if pos_px < MIN_POS_PIXELS:
                                if pos_px == 0:
                                    candidates.append((split, y1, y2, y0, x0, x_patch, m_patch, "NEG", 0))
                                continue
                            status, _ = classify_patch_against_transects(
                                aoi, y0, x0, pos_px, dt, transform, px_size_m, tx, ty, tslope
                            )

                        if status == "UNVALIDATED":
                            unval_pairs_by_loc.setdefault((y0, x0), []).append((y1, y2))
                        candidates.append((split, y1, y2, y0, x0, x_patch, m_patch, status, pos_px))
                    elif pos_px == 0:
                        candidates.append((split, y1, y2, y0, x0, x_patch, m_patch, "NEG", 0))

        fail_both_locs = set()
        for (y0, x0), plist in sorted(unval_pairs_by_loc.items()):
            if is_unvalidated_location_fail_both(aoi, y0, x0, plist, stacks, banklines_19_23, transform):
                fail_both_locs.add((y0, x0))
                excluded_fail_both_locs.append({"aoi": aoi, "y0": y0, "x0": x0, "pairs": [f"{a}->{b}" for a, b in plist]})

        # Pass 2: finalize pools, reclassifying FAIL_BOTH unvalidated locations' erosion pixels to ignore (255)
        pair_stats = {
            (y1, y2): {"pos": 0, "neg": 0, "excluded_fail_both": 0}
            for y1, y2 in year_pairs
        }
        for split, y1, y2, y0, x0, x_patch, m_patch, status, pos_px in candidates:
            if status == "NEG":
                pools[split]["neg"].append((x_patch, m_patch, (aoi, y1, y2, y0, x0, 0)))
                pair_stats[(y1, y2)]["neg"] += 1
                continue

            if status == "UNVALIDATED" and (y0, x0) in fail_both_locs:
                # Reclassify positive erosion pixels to ignore (255) and exclude from positive pool
                m_patch = np.where(m_patch == 1, np.uint8(255), m_patch)
                pair_stats[(y1, y2)]["excluded_fail_both"] += 1
                continue

            pools[split]["pos"].append((x_patch, m_patch, (aoi, y1, y2, y0, x0, pos_px)))
            pair_stats[(y1, y2)]["pos"] += 1
            cv_records.append(
                {"aoi": aoi, "split": split, "pair": f"{y1}->{y2}", "status": status, "pos_px": pos_px}
            )

        for y1, y2 in year_pairs:
            manifest_pairs.append(
                {
                    "aoi": aoi,
                    "t1": y1,
                    "t2": y2,
                    "kept_pos_tiles": pair_stats[(y1, y2)]["pos"],
                    "candidate_neg_tiles": pair_stats[(y1, y2)]["neg"],
                    "excluded_fail_both_tiles": pair_stats[(y1, y2)]["excluded_fail_both"],
                }
            )

    final_data = {}
    for split in ("train", "val"):
        pos_list = pools[split]["pos"]
        neg_list = pools[split]["neg"]
        assert len(pos_list) > 0, f"No positive erosion patches found for split={split}"

        n_neg_keep = min(len(neg_list), len(pos_list))
        neg_idx = rng.choice(len(neg_list), size=n_neg_keep, replace=False)
        selected = pos_list + [neg_list[int(i)] for i in neg_idx]
        perm = rng.permutation(len(selected))
        selected = [selected[int(i)] for i in perm]

        X = np.stack([item[0] for item in selected], axis=0).astype(np.float32)
        y = np.stack([item[1] for item in selected], axis=0).astype(np.uint8)
        metas = [item[2] for item in selected]
        final_data[split] = (X, y, metas)

    X_train, y_train, meta_train = final_data["train"]
    X_val, y_val, meta_val = final_data["val"]

    assert X_train.ndim == 4 and X_train.shape[1:] == (6, PATCH_SIZE, PATCH_SIZE)
    assert X_val.ndim == 4 and X_val.shape[1:] == (6, PATCH_SIZE, PATCH_SIZE)
    assert np.isfinite(X_train).all() and np.isfinite(X_val).all()
    all_years_used = {m[1] for m in meta_train + meta_val} | {m[2] for m in meta_train + meta_val}
    assert max(all_years_used) <= 2023 and min(all_years_used) >= 2019

    np.savez_compressed(OUT_DIR / "train_patches.npz", X=X_train, y=y_train)
    np.savez_compressed(OUT_DIR / "val_patches.npz", X=X_val, y=y_val)

    # Save visual triplet preview for the highest-erosion validation patch
    best_val_idx = int(np.argmax([m[5] for m in meta_val]))
    vx = X_val[best_val_idx]
    vy = y_val[best_val_idx]
    vmeta = meta_val[best_val_idx]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(vx[0], cmap="RdYlBu", vmin=-1, vmax=1)
    axes[0, 0].set_title(f"t1 ({vmeta[1]}) MNDWI")
    axes[0, 1].imshow(vx[3], cmap="RdYlBu", vmin=-1, vmax=1)
    axes[0, 1].set_title(f"t2 ({vmeta[2]}) MNDWI")

    vis_mask = np.zeros((*vy.shape, 3), dtype=np.float32)
    vis_mask[vy == 0] = [0.15, 0.20, 0.25]
    vis_mask[vy == 1] = [0.95, 0.20, 0.15]
    vis_mask[vy == 255] = [0.85, 0.85, 0.85]
    axes[0, 2].imshow(vis_mask)
    axes[0, 2].set_title(f"Change Mask (red=erosion: {vmeta[5]} px)")

    axes[1, 0].imshow(vx[2], cmap="gray", vmin=-1, vmax=1)
    axes[1, 0].set_title(f"t1 ({vmeta[1]}) SAR VV (norm)")
    axes[1, 1].imshow(vx[5], cmap="gray", vmin=-1, vmax=1)
    axes[1, 1].set_title(f"t2 ({vmeta[2]}) SAR VV (norm)")
    axes[1, 2].imshow(vx[4] - vx[1], cmap="BrBG", vmin=-1, vmax=1)
    axes[1, 2].set_title("NDVI Delta (t2 - t1)")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(
        f"Part 7 Triplet Check (Cleaned) | {vmeta[0]} | {vmeta[1]}->{vmeta[2]} | offset=({vmeta[3]},{vmeta[4]})",
        fontsize=11,
    )
    plt.tight_layout()
    preview_path = OUT_DIR / "sample_triplet_preview.png"
    plt.savefig(preview_path, dpi=150)
    plt.close(fig)

    df_cv = pd.DataFrame(cv_records)
    cv_counts = df_cv["status"].value_counts().to_dict()

    manifest = {
        "allowed_years": ALLOWED_YEARS,
        "years_verified_in_patches": sorted(all_years_used),
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "macro_block": MACRO_BLOCK,
        "val_macro_blocks": val_block_map,
        "quality_filters": {
            "flag_ratio_thresh": FLAG_RATIO_THRESH,
            "aoi_half_len_m": AOI_HALF_LEN_M,
            "excluded_fail_both_unvalidated_locations": excluded_fail_both_locs,
            "post_filter_status_counts": cv_counts,
        },
        "channels": ["t1_MNDWI", "t1_NDVI", "t1_SAR_VV", "t2_MNDWI", "t2_NDVI", "t2_SAR_VV"],
        "train": {
            "X_shape": list(X_train.shape),
            "y_shape": list(y_train.shape),
            "X_dtype": str(X_train.dtype),
            "y_dtype": str(y_train.dtype),
            "X_min_max": [float(X_train.min()), float(X_train.max())],
            "pos_tiles": len(pools["train"]["pos"]),
            "neg_tiles": int((np.array([m[5] for m in meta_train]) == 0).sum()),
            "pixel_counts": {
                "stable_0": int((y_train == 0).sum()),
                "erosion_1": int((y_train == 1).sum()),
                "ignore_255": int((y_train == 255).sum()),
            },
        },
        "val": {
            "X_shape": list(X_val.shape),
            "y_shape": list(y_val.shape),
            "X_dtype": str(X_val.dtype),
            "y_dtype": str(y_val.dtype),
            "X_min_max": [float(X_val.min()), float(X_val.max())],
            "pos_tiles": len(pools["val"]["pos"]),
            "neg_tiles": int((np.array([m[5] for m in meta_val]) == 0).sum()),
            "pixel_counts": {
                "stable_0": int((y_val == 0).sum()),
                "erosion_1": int((y_val == 1).sum()),
                "ignore_255": int((y_val == 255).sum()),
            },
        },
        "pair_breakdown": manifest_pairs,
    }
    manifest_path = OUT_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("=== FINALIZED PART 7 DATASET PREP COMPLETE ===")
    print(f"Years used (strict lock <=2023): {sorted(all_years_used)}")
    print(f"Excluded FAIL_BOTH unvalidated locations ({len(excluded_fail_both_locs)}): {excluded_fail_both_locs}")
    print(f"Train X: {X_train.shape} {X_train.dtype} range={manifest['train']['X_min_max']} | y: {y_train.shape} {y_train.dtype}")
    print(f"Train pixels: {manifest['train']['pixel_counts']}")
    print(f"Val   X: {X_val.shape} {X_val.dtype} range={manifest['val']['X_min_max']} | y: {y_val.shape} {y_val.dtype}")
    print(f"Val   pixels: {manifest['val']['pixel_counts']}")
    print("\n=== POST-EXCLUSION POSITIVE PATCH STATUS BREAKDOWN ===")
    print(df_cv["status"].value_counts().to_string())
    print("\nBy AOI & Split:")
    print(pd.crosstab([df_cv["aoi"], df_cv["split"]], df_cv["status"], margins=True).to_string())


if __name__ == "__main__":
    main()
