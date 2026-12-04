import os
import json
import argparse
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import substring
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, binary_dilation
from skimage.measure import label, regionprops, find_contours
from scipy.ndimage import binary_fill_holes
from PIL import Image

MIN_SEGMENT_LENGTH_M = 1000.0
MIN_POST_TRIM_LENGTH_M = 500.0
MIN_STRAIGHTNESS_RATIO = 0.30
MIN_REF_CONF_DROP = 0.15
TARGET_TRIM_SEG_M = 1500.0
REF_YEARS = {
    "primary_aoi": (2023, 2024),
    "secondary_aoi": (2019, 2023),
}


def load_raster(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.meta.copy(), src.transform, src.crs, src.nodata


def pixel_to_spatial(contour, transform):
    rows = contour[:, 0]
    cols = contour[:, 1]
    xs = transform.c + cols * transform.a + rows * transform.b
    ys = transform.f + cols * transform.d + rows * transform.e
    return np.column_stack((xs, ys))


def classify_edge_contact(contour, h, w):
    on_N = contour[:, 0] <= 1.5
    on_S = contour[:, 0] >= h - 2.5
    on_W = contour[:, 1] <= 1.5
    on_E = contour[:, 1] >= w - 2.5
    touches_edge = bool((on_N | on_S | on_W | on_E).any())

    def pt_edge(r, col):
        e = []
        if r <= 1.5:
            e.append("N")
        if r >= h - 2.5:
            e.append("S")
        if col <= 1.5:
            e.append("W")
        if col >= w - 2.5:
            e.append("E")
        return "".join(e) or "IN"

    se = f"{pt_edge(contour[0, 0], contour[0, 1])}->{pt_edge(contour[-1, 0], contour[-1, 1])}"
    if touches_edge and "IN" in se:
        all_e = "".join([k for k, m in [("N", on_N.any()), ("S", on_S.any()), ("W", on_W.any()), ("E", on_E.any())] if m])
        se = f"{all_e}->LOOP"
    return touches_edge, se


def eval_raster_noise(geom, fused_arr, ref_arr, scl_arr, nd_scl, shape, transform):
    mask = geometry_mask([geom.buffer(50.0)], out_shape=shape, transform=transform, invert=True)
    fused_vals = fused_arr[mask]
    ref_vals = ref_arr[mask]
    fused_mean = float(np.nanmean(fused_vals)) if np.any(~np.isnan(fused_vals)) else float("nan")
    ref_mean = float(np.nanmean(ref_vals)) if np.any(~np.isnan(ref_vals)) else float("nan")

    sv = scl_arr[mask]
    if nd_scl is not None and not np.isnan(nd_scl):
        sv = sv[sv != nd_scl]
    sv = sv[~np.isnan(sv)].astype(int)
    u, c = np.unique(sv, return_counts=True)
    tot = max(int(c.sum()), 1)
    cmap = {int(k): float(v * 100.0 / tot) for k, v in zip(u, c)}
    cls6_pct = cmap.get(6, 0.0)
    cls7_pct = cmap.get(7, 0.0)

    drop = (fused_mean - ref_mean) if (not np.isnan(fused_mean) and not np.isnan(ref_mean)) else 0.0
    is_noise = bool((cls7_pct >= cls6_pct) and (drop > MIN_REF_CONF_DROP))
    return is_noise, {
        "cls6_pct": round(cls6_pct, 1),
        "cls7_pct": round(cls7_pct, 1),
        "fused_mean": round(fused_mean, 3),
        "ref_fused_mean": round(ref_mean, 3),
        "fused_minus_ref": round(drop, 3),
    }


def trim_fixed_1500m_subsegments(line, edges_touched, fused_arr, ref_arr, scl_arr, nd_scl, shape, transform):
    L = float(line.length)
    n_segs = max(1, int(round(L / TARGET_TRIM_SEG_M)))
    step = L / n_segs
    noisy_indices = []
    sub_details = []

    for i in range(n_segs):
        d0, d1 = i * step, (i + 1) * step
        sub = substring(line, d0, d1)
        is_noise, rstats = eval_raster_noise(sub, fused_arr, ref_arr, scl_arr, nd_scl, shape, transform)
        if is_noise:
            noisy_indices.append(i)
            sub_details.append({"sub_idx": f"{i}/{n_segs}", "km": f"{d0/1000:.2f}-{d1/1000:.2f}", **rstats})

    if not noisy_indices:
        coords = list(line.coords)
        sr = round(float(Point(coords[0]).distance(Point(coords[-1]))) / L, 4) if L > 0 else 0.0
        return [(round(L, 1), edges_touched, sr, line)], [], 0

    noisy_set = set(noisy_indices)
    kept_spans = []
    run_start = None
    for i in range(n_segs):
        if i not in noisy_set and run_start is None:
            run_start = i
        elif i in noisy_set and run_start is not None:
            kept_spans.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        kept_spans.append((run_start, n_segs - 1))

    out_pieces = []
    dropped_short_pieces = 0
    for s_idx, e_idx in kept_spans:
        piece = substring(line, s_idx * step, (e_idx + 1) * step)
        p_len = round(float(piece.length), 1)
        if p_len >= MIN_POST_TRIM_LENGTH_M:
            coords = list(piece.coords)
            sr = round(float(Point(coords[0]).distance(Point(coords[-1]))) / float(piece.length), 4)
            tag = edges_touched if (s_idx == 0 and e_idx == n_segs - 1) else f"{edges_touched}[trim:{s_idx}-{e_idx}/{n_segs}]"
            out_pieces.append((p_len, tag, sr, piece))
        else:
            dropped_short_pieces += 1

    return out_pieces, sub_details, dropped_short_pieces


def generate_overlay_and_quadrants():
    print("\n=== GENERATING VISUAL SANITY CHECK & QUADRANTS ===")
    bg_path = "data/processed/primary_aoi/2023/s2_B04_clean.tif"
    bg_data, bg_meta, bg_transform, _, _ = load_raster(bg_path)

    fig, ax = plt.subplots(figsize=(14, 14))
    extent = [
        bg_transform.c,
        bg_transform.c + bg_transform.a * bg_meta["width"],
        bg_transform.f + bg_transform.e * bg_meta["height"],
        bg_transform.f,
    ]
    valid_bg = bg_data[~np.isnan(bg_data)]
    vmin, vmax = np.percentile(valid_bg, [2, 98])
    ax.imshow(bg_data, cmap="gray", extent=extent, alpha=0.7, vmin=vmin, vmax=vmax)

    colors = list(mcolors.TABLEAU_COLORS.values())[:8]
    legend_handles = []
    for i, year in enumerate(range(2019, 2027)):
        gj_path = f"data/processed/primary_aoi/{year}/bankline.geojson"
        if os.path.exists(gj_path):
            gdf = gpd.read_file(gj_path)
            if len(gdf) > 0:
                gdf.plot(ax=ax, color=colors[i], linewidth=1.8)
            legend_handles.append(Line2D([0], [0], color=colors[i], lw=2.2, label=f"{year} ({len(gdf)} segs)"))

    ax.set_title("Bankline Sub-Pixel Edge-Fragment Vectorization (2019-2026)\nPrimary AOI (Continuous confidence @ Otsu level)", fontsize=13)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", fontsize=11)
    ax.axis("off")

    out_png = "data/processed/bankline_overlay_primary_all_years.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"SUCCESS: Saved {out_png}")

    img = Image.open(out_png)
    w, h = img.size
    pad_x, pad_y = int(0.03 * w), int(0.03 * h)
    mx, my = w // 2, h // 2
    boxes = {"NW": (0, 0, mx + pad_x, my + pad_y), "NE": (mx - pad_x, 0, w, my + pad_y),
             "SW": (0, my - pad_y, mx + pad_x, h), "SE": (mx - pad_x, my - pad_y, w, h)}
    for name, box in boxes.items():
        q_path = f"data/processed/overlay_quadrant_{name}.png"
        img.crop(box).save(q_path)
        print(f"Saved {q_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aoi", choices=["primary_aoi", "secondary_aoi"], default=None)
    parser.add_argument("--year", type=int, default=None)
    args = parser.parse_args()

    aois = [args.aoi] if args.aoi else ["primary_aoi", "secondary_aoi"]
    years = [args.year] if args.year else list(range(2019, 2027))

    for aoi in aois:
        ref_prim, ref_alt = REF_YEARS[aoi]
        ref_prim_arr, _, _, _, _ = load_raster(f"data/processed/{aoi}/{ref_prim}/fused_water_confidence.tif")
        ref_alt_arr, _, _, _, _ = load_raster(f"data/processed/{aoi}/{ref_alt}/fused_water_confidence.tif")

        out_dir = f"data/processed/{aoi}"
        report_path = f"{out_dir}/bankline_report.json"
        report = json.load(open(report_path)) if (args.year and os.path.exists(report_path)) else {}

        print(f"\n--- Processing {aoi.upper()} (years={years}) ---")
        for year in years:
            fused_path = f"{out_dir}/{year}/fused_water_confidence.tif"
            if not os.path.exists(fused_path):
                continue

            fused_conf, meta, transform, crs, _ = load_raster(fused_path)
            scl_arr, _, _, _, nd_scl = load_raster(f"data/cache/{aoi}/{year}/s2_SCL.tif")
            ref_arr = ref_alt_arr if year == ref_prim else ref_prim_arr

            h, w = fused_conf.shape
            valid_mask = ~np.isnan(fused_conf)
            thresh = float(threshold_otsu(fused_conf[valid_mask]))

            bw_raw = np.zeros_like(fused_conf, dtype=bool)
            bw_raw[valid_mask] = (fused_conf[valid_mask] > thresh)

            is_2021_prim = (aoi == "primary_aoi" and year == 2021)
            closing_r = 1 if is_2021_prim else 3
            binary_water = closing(bw_raw, disk(closing_r))

            labeled = label(binary_water)
            props = sorted(regionprops(labeled), key=lambda x: x.area, reverse=True)
            largest_blob = props[0]
            pct_largest = float((largest_blob.area / np.sum(binary_water)) * 100.0)
            flag_fragmented = bool(pct_largest < 50.0)
            main_mask = (labeled == largest_blob.label)

            main_filled = binary_fill_holes(main_mask)
            holes_mask = main_filled & ~main_mask

            # Sub-pixel interpolation on continuous confidence raster at level=thresh,
            # restricted to 1-pixel 8-connected collar of main_filled (and interior holes clamped above thresh)
            fused_clean = np.nan_to_num(fused_conf, nan=0.0)
            outer_roi = binary_dilation(main_filled, np.ones((3, 3), dtype=bool))
            fused_outer = np.where(outer_roi, fused_clean, 0.0)
            fused_outer[holes_mask] = np.maximum(fused_outer[holes_mask], thresh + 0.05)

            inner_roi = binary_dilation(holes_mask, np.ones((3, 3), dtype=bool))
            fused_inner = np.where(inner_roi, fused_clean, thresh + 0.05)

            outer_contours = find_contours(fused_outer, thresh)
            inner_contours = find_contours(fused_inner, thresh)

            candidates = []
            dropped_short_outer = 0
            interior_lengths = []

            for c in outer_contours:
                if len(c) < 2:
                    continue
                coords = pixel_to_spatial(c, transform)
                line = LineString(coords)
                length_m = round(float(line.length), 1)
                touches_edge, edges_touched = classify_edge_contact(c, h, w)
                if touches_edge:
                    if length_m >= MIN_SEGMENT_LENGTH_M:
                        ep_dist = float(Point(coords[0]).distance(Point(coords[-1])))
                        sr = round(ep_dist / float(line.length), 4) if line.length > 0 else 0.0
                        candidates.append((length_m, edges_touched, sr, line))
                    else:
                        dropped_short_outer += 1
                else:
                    interior_lengths.append(length_m)

            for c in inner_contours:
                if len(c) < 2:
                    continue
                coords = pixel_to_spatial(c, transform)
                interior_lengths.append(round(float(LineString(coords).length), 1))

            candidates.sort(key=lambda x: x[0], reverse=True)
            interior_lengths.sort(reverse=True)

            # Stage 1: Whole-fragment combined straightness + raster-noise filter (all years)
            stage1_kept = []
            discarded_combined = []
            for length_m, edges_touched, sr, line in candidates:
                if sr < MIN_STRAIGHTNESS_RATIO:
                    is_noise, rstats = eval_raster_noise(
                        line, fused_conf, ref_arr, scl_arr, nd_scl, (h, w), transform
                    )
                    if is_noise:
                        discarded_combined.append({
                            "length_m": length_m, "straightness_ratio": sr, "edges_touched": edges_touched, **rstats
                        })
                        continue
                stage1_kept.append((length_m, edges_touched, sr, line))

            # Stage 2: 1500m fixed-segment trimming ONLY for 2021 primary_aoi
            final_records = []
            trimmed_events = []
            dropped_lt_500m = 0
            if is_2021_prim:
                for length_m, edges_touched, sr, line in stage1_kept:
                    pieces, sub_details, d_short = trim_fixed_1500m_subsegments(
                        line, edges_touched, fused_conf, ref_arr, scl_arr, nd_scl, (h, w), transform
                    )
                    dropped_lt_500m += d_short
                    if sub_details:
                        trimmed_events.append({
                            "orig_length_m": length_m,
                            "orig_edges": edges_touched,
                            "noisy_1500m_subsegments": sub_details,
                            "resulting_lengths_m": [p[0] for p in pieces],
                        })
                    final_records.extend(pieces)
            else:
                final_records = list(stage1_kept)

            final_records.sort(key=lambda x: x[0], reverse=True)
            kept_lengths = [r[0] for r in final_records]
            kept_edges = [r[1] for r in final_records]
            kept_straights = [r[2] for r in final_records]
            kept_lines = [r[3] for r in final_records]

            gdf = gpd.GeoDataFrame(
                {
                    "year": [year] * len(kept_lines),
                    "aoi": [aoi] * len(kept_lines),
                    "fragment_id": list(range(len(kept_lines))),
                    "length_m": kept_lengths,
                    "edges_touched": kept_edges,
                    "straightness_ratio": kept_straights,
                },
                geometry=kept_lines,
                crs=crs,
            )
            gdf_path = f"{out_dir}/{year}/bankline.geojson"
            gdf.to_file(gdf_path, driver="GeoJSON")

            with open(gdf_path, "r") as gf:
                saved_features = len(json.load(gf)["features"])
            assert saved_features == len(kept_lines)

            mode_str = "disk(1)+1500m-trim" if is_2021_prim else "disk(3)+whole-only"
            print(f"[{year}] Mode: {mode_str} | Thresh: {thresh:.3f} | Largest: {pct_largest:.1f}% | Kept: {len(kept_lines)} | Lens: {kept_lengths[:4]}")

            report[str(year)] = {
                "otsu_threshold": thresh,
                "closing_radius_used": closing_r,
                "trim_1500m_applied": bool(is_2021_prim),
                "subpixel_contour_level": "otsu_threshold_on_continuous_fused_conf",
                "num_water_blobs": len(props),
                "largest_blob_pct": pct_largest,
                "fragmented_flag": flag_fragmented,
                "threshold_flag": False,
                "min_length_threshold_used": MIN_SEGMENT_LENGTH_M,
                "min_post_trim_length_used": MIN_POST_TRIM_LENGTH_M if is_2021_prim else None,
                "combined_noise_rule": f"sr<{MIN_STRAIGHTNESS_RATIO} AND cls7>=cls6 AND (fused-ref)>{MIN_REF_CONF_DROP}",
                "raw_outer_contour_count": len(outer_contours),
                "kept_baseline_length_only_count": len(candidates),
                "kept_stage1_count": len(stage1_kept),
                "kept_segment_count": len(kept_lines),
                "kept_segment_lengths_m": kept_lengths,
                "kept_segment_edges": kept_edges,
                "kept_segment_straightness": kept_straights,
                "discarded_noise_count": len(discarded_combined),
                "discarded_noise": discarded_combined,
                "subsegment_trimmed_count": len(trimmed_events),
                "subsegment_trimmed": trimmed_events,
                "dropped_lt_500m_post_trim": dropped_lt_500m,
                "dropped_short_outer_count": dropped_short_outer,
                "interior_island_count": len(interior_lengths),
                "interior_island_lengths_m": interior_lengths[:5],
            }

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

    if args.aoi is None or args.aoi == "primary_aoi":
        generate_overlay_and_quadrants()


if __name__ == "__main__":
    main()
