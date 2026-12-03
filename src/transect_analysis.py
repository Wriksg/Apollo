import os
import traceback
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import pymannkendall as mk
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from shapely.geometry import LineString, MultiLineString, Point
from scipy.ndimage import gaussian_filter1d, binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk
from skimage.measure import label, regionprops

AOIS = ["primary_aoi", "secondary_aoi"]
YEARS = list(range(2019, 2027))
BASELINE_YEAR = 2023
TRANSECT_SPACING_M = 100.0
MIN_VALID_YEARS = 5
RESAMPLE_STEP_M = 50.0
SMOOTH_SIGMA = 3.0  # 3 * 50m = 150m Gaussian smoothing along 2023 bank baseline
SELECTION_RULE = "nearest_to_2023_baseline"

# Locked Part 6 transect half-lengths (meters); primary_aoi=1100m validated across all 7 2023 fragments
LOCKED_HALF_LEN_M = {
    "primary_aoi": 1100.0,
    "secondary_aoi": 2000.0,
}


def load_2023_water_mask(aoi):
    path = f"data/processed/{aoi}/{BASELINE_YEAR}/fused_water_confidence.tif"
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        t = src.transform
    valid = ~np.isnan(arr)
    bw = np.zeros_like(arr, dtype=bool)
    bw[valid] = arr[valid] > float(threshold_otsu(arr[valid]))
    bw = closing(bw, disk(3))
    lab = label(bw)
    props = sorted(regionprops(lab), key=lambda x: x.area, reverse=True)
    main_filled = binary_fill_holes(lab == props[0].label)
    return main_filled, t


def smooth_baseline_line(line):
    """Resample 2023 bank fragment at 50m and apply endpoint-pinned Gaussian smoothing.
    Option B justification: Ganga-Padma at Manikchak/Sahibganj is 2-5 km wide and braided;
    a smoothed 2023 bankline baseline avoids 5-6 km cross-braid skew from a single mid-channel
    skeleton and keeps 2023 baseline position at ~0 m for local perpendicular retreat tracking."""
    L = float(line.length)
    n_pts = max(5, int(round(L / RESAMPLE_STEP_M)) + 1)
    dists = np.linspace(0.0, L, n_pts)
    pts = np.array([[line.interpolate(d).x, line.interpolate(d).y] for d in dists])
    if len(pts) >= 7:
        xs = gaussian_filter1d(pts[:, 0], sigma=SMOOTH_SIGMA, mode="nearest")
        ys = gaussian_filter1d(pts[:, 1], sigma=SMOOTH_SIGMA, mode="nearest")
        xs[0], ys[0] = pts[0, 0], pts[0, 1]
        xs[-1], ys[-1] = pts[-1, 0], pts[-1, 1]
        pts = np.column_stack((xs, ys))
    return LineString(pts)


def is_water_at(x, y, water_mask, transform):
    h, w = water_mask.shape
    col = int(round((x - transform.c) / transform.a))
    row = int(round((y - transform.f) / transform.e))
    if 0 <= row < h and 0 <= col < w:
        return bool(water_mask[row, col])
    return None


def orient_landward_normal(p0, nx, ny, water_mask, transform):
    """Orient normal so +distance is landward (retreat/erosion > 0) and -distance is waterward."""
    score_pos_land = 0
    score_neg_land = 0
    for d in (30.0, 60.0, 100.0):
        w_pos = is_water_at(p0.x + d * nx, p0.y + d * ny, water_mask, transform)
        w_neg = is_water_at(p0.x - d * nx, p0.y - d * ny, water_mask, transform)
        if w_pos is False:
            score_pos_land += 1
        if w_neg is False:
            score_neg_land += 1
        if w_pos is True:
            score_neg_land += 1
        if w_neg is True:
            score_pos_land += 1
    if score_neg_land > score_pos_land:
        return -nx, -ny
    return nx, ny


def check_baseline_persistence(gdf_2023, yearly_gdfs):
    """Flag baseline fragments matched <150m in >=4 of 7 comparison years as persistent (do not exclude)."""
    comp_years = [yr for yr in YEARS if yr != BASELINE_YEAR and yr in yearly_gdfs and len(yearly_gdfs[yr]) > 0]
    persistence = {}
    print("Baseline persistence check (<150m nearest match in >=4/7 comparison years):")
    for _, row in gdf_2023.iterrows():
        bfid = int(row["fragment_id"])
        geom = row.geometry
        n_near = 0
        yr_dists = []
        for yr in comp_years:
            d_min = float(yearly_gdfs[yr].geometry.distance(geom).min())
            yr_dists.append(round(d_min, 1))
            if d_min < 150.0:
                n_near += 1
        is_persistent = n_near >= 4
        persistence[bfid] = (is_persistent, n_near)
        status = "PERSISTENT - DO NOT EXCLUDE" if is_persistent else "variable/migrating"
        print(f"  frag_{bfid} (len={float(row['length_m']):8.1f}m): <150m in {n_near}/{len(comp_years)} yrs -> [{status}] | dists={yr_dists}")
    return persistence


def extract_intersection_points(geom):
    pts = []
    if geom.is_empty:
        return pts
    gtype = geom.geom_type
    if gtype == "Point":
        pts.append(geom)
    elif gtype == "MultiPoint":
        pts.extend(list(geom.geoms))
    elif gtype in ("LineString", "LinearRing"):
        pts.append(geom.interpolate(0.5, normalized=True))
    elif gtype == "GeometryCollection":
        for sub in geom.geoms:
            pts.extend(extract_intersection_points(sub))
    return pts


def time_aware_sens_slope(years, dists):
    """Pairwise Theil-Sen slope in m/year using exact year deltas (handles missing years cleanly)."""
    slopes = []
    n = len(years)
    for i in range(n):
        for j in range(i + 1, n):
            dt = years[j] - years[i]
            if dt > 0:
                slopes.append((dists[j] - dists[i]) / float(dt))
    return float(np.median(slopes)) if slopes else float("nan")


def process_aoi(aoi, error_log):
    print(f"\n================ PART 6: TRANSECT ANALYSIS ({aoi.upper()}) ================")
    out_dir = f"data/processed/{aoi}"

    yearly_gdfs = {}
    for yr in YEARS:
        p = f"{out_dir}/{yr}/bankline.geojson"
        if os.path.exists(p):
            yearly_gdfs[yr] = gpd.read_file(p)
        else:
            print(f"[{yr}] Missing bankline.geojson — will be treated as missing data.")

    if BASELINE_YEAR not in yearly_gdfs or len(yearly_gdfs[BASELINE_YEAR]) == 0:
        raise ValueError(f"Missing {BASELINE_YEAR} baseline bankline.geojson for {aoi}")

    gdf_2023 = yearly_gdfs[BASELINE_YEAR]
    crs = gdf_2023.crs
    half_len = float(LOCKED_HALF_LEN_M[aoi])
    if aoi == "primary_aoi":
        assert half_len == 1100.0, f"Expected locked primary_aoi half_len=1100.0, got {half_len}"
        assert 5 in set(gdf_2023["fragment_id"].astype(int)), "frag_5 missing from primary_aoi 2023 baseline!"

    persistence = check_baseline_persistence(gdf_2023, yearly_gdfs)
    if aoi == "primary_aoi":
        assert persistence[5][0], "frag_5 expected to be flagged PERSISTENT - DO NOT EXCLUDE!"

    water_mask_2023, transform_2023 = load_2023_water_mask(aoi)

    smoothed_frags = []
    for _, row in gdf_2023.iterrows():
        bfid = int(row["fragment_id"])
        smoothed_frags.append((bfid, smooth_baseline_line(row.geometry)))

    print(
        f"Config locked: half_len=+/-{half_len:.0f}m (total {2*half_len:.0f}m) | "
        f"Baseline 2023 fragments kept: {len(smoothed_frags)} | Total len: {sum(f[1].length for f in smoothed_frags):.1f}m"
    )

    transects = []
    tid = 0
    for bfid, bline in smoothed_frags:
        L = float(bline.length)
        if L < TRANSECT_SPACING_M:
            continue
        s_vals = np.arange(0.5 * TRANSECT_SPACING_M, L - 0.4 * TRANSECT_SPACING_M, TRANSECT_SPACING_M)
        for s in s_vals:
            p0 = bline.interpolate(float(s))
            p_prev = bline.interpolate(max(0.0, float(s) - 25.0))
            p_next = bline.interpolate(min(L, float(s) + 25.0))
            dx = p_next.x - p_prev.x
            dy = p_next.y - p_prev.y
            norm = np.hypot(dx, dy)
            if norm < 1e-6:
                continue
            nx, ny = -dy / norm, dx / norm
            nx, ny = orient_landward_normal(p0, nx, ny, water_mask_2023, transform_2023)
            t_line = LineString([
                (p0.x - half_len * nx, p0.y - half_len * ny),
                (p0.x + half_len * nx, p0.y + half_len * ny),
            ])
            transects.append({
                "transect_id": tid,
                "baseline_frag_id": bfid,
                "persistent_frag": bool(persistence[bfid][0]),
                "baseline_dist_m": round(float(s), 1),
                "baseline_x": round(float(p0.x), 2),
                "baseline_y": round(float(p0.y), 2),
                "nx": float(nx),
                "ny": float(ny),
                "half_len_m": half_len,
                "geometry": t_line,
            })
            tid += 1

    t_gdf = gpd.GeoDataFrame(transects, crs=crs)
    t_out_cols = [
        "transect_id", "baseline_frag_id", "persistent_frag",
        "baseline_dist_m", "baseline_x", "baseline_y", "half_len_m", "geometry",
    ]
    t_gdf[t_out_cols].to_file(f"{out_dir}/transects.geojson", driver="GeoJSON")
    print(f"Generated {len(t_gdf)} transects -> {out_dir}/transects.geojson")

    sindexes = {yr: gdf.sindex for yr, gdf in yearly_gdfs.items() if len(gdf) > 0}

    results_rows = []
    trends_rows = []
    missing_year_slots = 0

    for tr in transects:
        t_id = tr["transect_id"]
        bfid = tr["baseline_frag_id"]
        p0x, p0y = tr["baseline_x"], tr["baseline_y"]
        nx, ny = tr["nx"], tr["ny"]
        t_geom = tr["geometry"]

        series_years = []
        series_dists = []
        n_multi_hit = 0

        for yr in YEARS:
            if yr not in sindexes:
                missing_year_slots += 1
                continue
            gdf_yr = yearly_gdfs[yr]
            cand_idx = list(sindexes[yr].intersection(t_geom.bounds))
            yr_hits = []

            for idx in cand_idx:
                row_yr = gdf_yr.iloc[idx]
                inter = t_geom.intersection(row_yr.geometry)
                pts = extract_intersection_points(inter)
                for pt in pts:
                    signed_d = (pt.x - p0x) * nx + (pt.y - p0y) * ny
                    yr_hits.append((abs(signed_d), float(signed_d), int(row_yr["fragment_id"])))

            if not yr_hits:
                missing_year_slots += 1
                continue

            if len(yr_hits) > 1:
                n_multi_hit += 1

            yr_hits.sort(key=lambda x: x[0])
            nearest_signed_d = yr_hits[0][1]

            series_years.append(yr)
            series_dists.append(nearest_signed_d)

            for rank, (abs_d, s_d, f_id) in enumerate(yr_hits):
                results_rows.append({
                    "transect_id": t_id,
                    "baseline_frag_id": bfid,
                    "year": yr,
                    "bank_distance_m": round(s_d, 2),
                    "abs_distance_m": round(abs_d, 2),
                    "fragment_id": f_id,
                    "selected_nearest": bool(rank == 0),
                })

        n_valid = len(series_years)
        if n_valid < MIN_VALID_YEARS:
            trends_rows.append({
                "transect_id": t_id,
                "baseline_frag_id": bfid,
                "baseline_x": p0x,
                "baseline_y": p0y,
                "trend": "insufficient_data",
                "sens_slope_m_per_yr": np.nan,
                "p_value": np.nan,
                "n_valid_years": n_valid,
                "n_multi_hit_years": n_multi_hit,
                "selection_rule": SELECTION_RULE,
                "flag": "insufficient_data",
            })
        else:
            mk_res = mk.original_test(np.array(series_dists, dtype=float))
            slope_m_yr = time_aware_sens_slope(series_years, series_dists)
            p_val = float(mk_res.p)
            if p_val > 0.05:
                flag = "high_p_value"
                trend_lbl = f"no_sig_trend ({mk_res.trend})"
            else:
                flag = "significant"
                if slope_m_yr > 0:
                    trend_lbl = "increasing_erosion"
                elif slope_m_yr < 0:
                    trend_lbl = "decreasing_accretion"
                else:
                    trend_lbl = "no_trend"

            trends_rows.append({
                "transect_id": t_id,
                "baseline_frag_id": bfid,
                "baseline_x": p0x,
                "baseline_y": p0y,
                "trend": trend_lbl,
                "sens_slope_m_per_yr": round(slope_m_yr, 3),
                "p_value": round(p_val, 5),
                "n_valid_years": n_valid,
                "n_multi_hit_years": n_multi_hit,
                "selection_rule": SELECTION_RULE,
                "flag": flag,
            })

    res_df = pd.DataFrame(results_rows)
    tr_df = pd.DataFrame(trends_rows)
    res_df.to_csv(f"{out_dir}/transect_results.csv", index=False)
    tr_df.to_csv(f"{out_dir}/transect_trends.csv", index=False)

    n_total = len(tr_df)
    n_insuff = int((tr_df["flag"] == "insufficient_data").sum())
    n_high_p = int((tr_df["flag"] == "high_p_value").sum())
    n_sig = int((tr_df["flag"] == "significant").sum())
    sig_ero = tr_df[(tr_df["flag"] == "significant") & (tr_df["sens_slope_m_per_yr"] > 0)]
    sig_acc = tr_df[(tr_df["flag"] == "significant") & (tr_df["sens_slope_m_per_yr"] < 0)]

    print(f"Saved {len(res_df)} intersection rows -> {out_dir}/transect_results.csv (missing year-slots: {missing_year_slots})")
    print(f"Saved {n_total} transect trends -> {out_dir}/transect_trends.csv")
    print(
        f"Summary ({aoi}): total={n_total} | valid_tested={n_total - n_insuff} "
        f"[significant(p<=0.05)={n_sig}: erosion={len(sig_ero)}, accretion={len(sig_acc)} | high_p_value(p>0.05)={n_high_p}] "
        f"| insufficient_data(<{MIN_VALID_YEARS}yrs)={n_insuff}"
    )
    if len(sig_ero) > 0:
        print(
            f"  Significant erosion rates (m/yr): median={sig_ero['sens_slope_m_per_yr'].median():.2f}, "
            f"p90={sig_ero['sens_slope_m_per_yr'].quantile(0.9):.2f}, max={sig_ero['sens_slope_m_per_yr'].max():.2f}"
        )

    return t_gdf, yearly_gdfs, smoothed_frags


def save_primary_sanity_plot(t_gdf, yearly_gdfs, smoothed_frags):
    bg_path = f"data/processed/primary_aoi/{BASELINE_YEAR}/s2_B04_clean.tif"
    with rasterio.open(bg_path) as src:
        bg = src.read(1).astype(np.float32)
        t = src.transform
        h, w = bg.shape

    valid_bg = bg[~np.isnan(bg)]
    vmin, vmax = np.percentile(valid_bg, [2, 98])
    extent = [t.c, t.c + t.a * w, t.f + t.e * h, t.f]

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(bg, cmap="gray", extent=extent, alpha=0.75, vmin=vmin, vmax=vmax)

    colors = list(mcolors.TABLEAU_COLORS.values())[:8]
    legend_handles = []
    for i, yr in enumerate(YEARS):
        if yr in yearly_gdfs and len(yearly_gdfs[yr]) > 0:
            yearly_gdfs[yr].plot(ax=ax, color=colors[i], linewidth=1.3, alpha=0.8)
            legend_handles.append(Line2D([0], [0], color=colors[i], lw=2.0, label=str(yr)))

    for _, bline in smoothed_frags:
        bx, by = bline.xy
        ax.plot(bx, by, color="yellow", linewidth=1.8, linestyle="--", alpha=0.9)
    legend_handles.append(Line2D([0], [0], color="yellow", lw=2.0, ls="--", label="2023 Smoothed Baseline"))

    n_t = len(t_gdf)
    idxs = np.linspace(0, n_t - 1, min(12, n_t), dtype=int)
    sub_t = t_gdf.iloc[idxs]
    sub_t.plot(ax=ax, color="cyan", linewidth=2.2)
    for _, row in sub_t.iterrows():
        coords = list(row.geometry.coords)
        ax.scatter([coords[1][0]], [coords[1][1]], color="red", marker="^", s=45, zorder=6)
        ax.text(coords[1][0], coords[1][1], f" T{int(row['transect_id'])}", color="red", fontsize=9, fontweight="bold")
    legend_handles.append(Line2D([0], [0], color="cyan", lw=2.2, label=f"Sample Transects (n={len(sub_t)}/{n_t})"))
    legend_handles.append(Line2D([0], [0], color="red", marker="^", lw=0, markersize=7, label="Landward (+) End"))

    ax.set_title("Part 6 Sanity Check: Perpendicular Transects over 2019-2026 Banklines (Primary AOI, half_len=1100m)", fontsize=13)
    ax.legend(handles=legend_handles, loc="upper right", fontsize=10)
    ax.axis("off")

    out_png = "data/processed/transect_sanity_check_primary.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved visual sanity check -> {out_png}")


def main():
    error_log = "data/processed/transect_errors.log"
    if os.path.exists(error_log):
        os.remove(error_log)

    primary_artifacts = None
    for aoi in AOIS:
        try:
            res = process_aoi(aoi, error_log)
            if aoi == "primary_aoi":
                primary_artifacts = res
        except Exception as e:
            print(f"[{aoi}] FAILED: {e}")
            with open(error_log, "a") as ef:
                ef.write(f"[{aoi}] {traceback.format_exc()}\n")

    if primary_artifacts is not None:
        try:
            save_primary_sanity_plot(*primary_artifacts)
        except Exception as e:
            print(f"[PLOT] FAILED: {e}")
            with open(error_log, "a") as ef:
                ef.write(f"[PLOT] {traceback.format_exc()}\n")


if __name__ == "__main__":
    main()
