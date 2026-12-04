import os
import json
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from PIL import Image

AOIS = ["primary_aoi", "secondary_aoi"]
YEARS = list(range(2019, 2027))


def endpoints(geom):
    coords = list(geom.coords)
    return Point(coords[0]), Point(coords[-1])


def min_endpoint_pair_dist(g1, g2):
    s1, e1 = endpoints(g1)
    s2, e2 = endpoints(g2)
    return min(s1.distance(s2), s1.distance(e2), e1.distance(s2), e1.distance(e2))


def aligned_endpoint_dist(g1, g2):
    s1, e1 = endpoints(g1)
    s2, e2 = endpoints(g2)
    return 0.5 * min(s1.distance(s2) + e1.distance(e2), s1.distance(e2) + e1.distance(s2))


def edge_penalty(e1, e2):
    if e1 == e2:
        return 0.0
    s1 = set(e1.replace("->", "").replace("LOOP", ""))
    s2 = set(e2.replace("->", "").replace("LOOP", ""))
    if s1 == s2:
        return 250.0
    return 500.0


def audit_aoi(aoi):
    print(f"\n================ {aoi.upper()} COHERENCE AUDIT ================")
    yearly_gdfs = {}
    for y in YEARS:
        p = f"data/processed/{aoi}/{y}/bankline.geojson"
        if os.path.exists(p):
            yearly_gdfs[y] = gpd.read_file(p)

    rows = []
    isolated_details = []
    yoy_flags = []

    for y in YEARS:
        if y not in yearly_gdfs:
            continue
        gdf = yearly_gdfs[y]
        n = len(gdf)

        # 1. Same-year endpoint-to-endpoint isolation (>500m)
        iso_frags = []
        for i in range(n):
            if n == 1:
                continue
            gi = gdf.iloc[i].geometry
            dists = [min_endpoint_pair_dist(gi, gdf.iloc[j].geometry) for j in range(n) if j != i]
            nearest_d = min(dists)
            if nearest_d > 500.0:
                fid = int(gdf.iloc[i]["fragment_id"])
                iso_frags.append(fid)
                isolated_details.append(
                    f"  [ISO >500m] {y} frag_{fid} ({gdf.iloc[i]['edges_touched']}, len={gdf.iloc[i]['length_m']}m): nearest_ep={nearest_d:.1f}m"
                )

        # 2. Year-over-year matching & centroid shift (>200m)
        max_shift = None
        driver = "-"
        if (y - 1) in yearly_gdfs:
            prev = yearly_gdfs[y - 1]
            max_shift = -1.0
            for i in range(n):
                r_curr = gdf.iloc[i]
                g_curr = r_curr.geometry
                fid = int(r_curr["fragment_id"])
                best_score = float("inf")
                best_prev = None
                best_ep = None
                for j in range(len(prev)):
                    r_prev = prev.iloc[j]
                    ep_d = aligned_endpoint_dist(g_curr, r_prev.geometry)
                    score = ep_d + edge_penalty(str(r_curr["edges_touched"]), str(r_prev["edges_touched"]))
                    if score < best_score:
                        best_score = score
                        best_prev = r_prev
                        best_ep = ep_d

                c_shift = float(g_curr.centroid.distance(best_prev.geometry.centroid))
                if c_shift > max_shift:
                    max_shift = c_shift
                    driver = f"frag_{fid}->{int(best_prev['fragment_id'])} ({r_curr['edges_touched']} vs {best_prev['edges_touched']})"

                if c_shift > 200.0:
                    yoy_flags.append(
                        f"  [YOY >200m] {y-1}->{y} frag_{fid} ({r_curr['edges_touched']}, {r_curr['length_m']}m) "
                        f"matched prev frag_{int(best_prev['fragment_id'])} ({best_prev['edges_touched']}, {best_prev['length_m']}m): "
                        f"centroid_shift={c_shift:.1f}m, aligned_ep_dist={best_ep:.1f}m"
                    )

        rows.append((y, n, len(iso_frags), iso_frags, max_shift, driver))

    print(f"{'year':>4} | {'frags':>5} | {'iso>500m':>8} | {'max_yoy_shift_m':>15} | {'driving_fragment'}")
    print("-" * 82)
    for y, n, n_iso, iso_ids, ms, drv in rows:
        ms_str = f"{ms:15.1f}" if ms is not None else f"{'N/A':>15}"
        iso_str = f"{n_iso} {iso_ids if iso_ids else ''}".strip()
        print(f"{y:4d} | {n:5d} | {iso_str:>8} | {ms_str} | {drv}")

    if isolated_details:
        print("\nIsolated fragments (>500m):")
        for line in isolated_details:
            print(line)
    if yoy_flags:
        print("\nYoY centroid shifts (>200m):")
        for line in yoy_flags:
            print(line)


def crop_quadrants():
    src_path = "data/processed/bankline_overlay_primary_all_years.png"
    img = Image.open(src_path)
    w, h = img.size
    pad_x = int(0.03 * w)
    pad_y = int(0.03 * h)
    mx, my = w // 2, h // 2
    boxes = {
        "NW": (0, 0, mx + pad_x, my + pad_y),
        "NE": (mx - pad_x, 0, w, my + pad_y),
        "SW": (0, my - pad_y, mx + pad_x, h),
        "SE": (mx - pad_x, my - pad_y, w, h),
    }
    print(f"\n=== QUADRANT CROPS FROM {src_path} ({w}x{h}) ===")
    for name, box in boxes.items():
        out_p = f"data/processed/overlay_quadrant_{name}.png"
        crop = img.crop(box)
        crop.save(out_p)
        print(f"Saved {out_p} ({crop.size[0]}x{crop.size[1]})")


def main():
    for aoi in AOIS:
        audit_aoi(aoi)
    crop_quadrants()


if __name__ == "__main__":
    main()
