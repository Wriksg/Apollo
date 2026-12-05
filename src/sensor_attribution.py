import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
AOIS = ["primary_aoi", "secondary_aoi"]
YEARS = list(range(2019, 2027))


def sample_transect_coords(geom, step_m: float = 10.0) -> list[tuple[float, float]]:
    if geom.geom_type == "MultiLineString":
        lines = list(geom.geoms)
    elif geom.geom_type == "LineString":
        lines = [geom]
    else:
        return [(geom.centroid.x, geom.centroid.y)]

    pts: list[tuple[float, float]] = []
    for line in lines:
        length = line.length
        if length <= 0:
            c = line.coords[0]
            pts.append((c[0], c[1]))
            continue
        n_steps = max(2, int(np.ceil(length / step_m)) + 1)
        for d in np.linspace(0.0, length, n_steps):
            p = line.interpolate(float(d))
            pts.append((p.x, p.y))
    return pts


def read_band_nan(path: Path) -> tuple[np.ndarray, rasterio.Affine, str]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        transform = src.transform
        crs = src.crs.to_string() if src.crs else ""
    if nodata is not None and not np.isnan(nodata):
        arr = np.where(np.isclose(arr, nodata), np.nan, arr)
    return arr, transform, crs


def run_aoi(aoi: str) -> Path:
    aoi_dir = PROCESSED_DIR / aoi
    gj_path = aoi_dir / "transects.geojson"
    assert gj_path.exists(), f"Missing {gj_path}"

    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    src_crs = gj.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    features = gj["features"]

    _, ref_transform, dst_crs = read_band_nan(aoi_dir / "2019" / "fused_water_confidence.tif")
    transformer = None
    if dst_crs and src_crs and src_crs != dst_crs:
        norm_src = "EPSG:4326" if "CRS84" in src_crs or "4326" in src_crs else src_crs
        if norm_src != dst_crs:
            transformer = Transformer.from_crs(norm_src, dst_crs, always_xy=True)

    transect_pixels: list[tuple[str, np.ndarray, np.ndarray]] = []
    for idx, feat in enumerate(features):
        props = feat.get("properties") or {}
        tid = props.get("transect_id", props.get("id", f"T_{idx:04d}"))
        geom = shape(feat["geometry"])
        if transformer is not None:
            geom = shapely_transform(transformer.transform, geom)
        coords = sample_transect_coords(geom, step_m=10.0)
        rows, cols = [], []
        seen = set()
        for x, y in coords:
            r, c = rasterio.transform.rowcol(ref_transform, x, y)
            if (r, c) not in seen:
                seen.add((r, c))
                rows.append(r)
                cols.append(c)
        transect_pixels.append((str(tid), np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32)))

    out_csv = aoi_dir / "transect_sensor_attribution.csv"
    rows_written = 0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["transect_id", "year", "pct_optical_weighted", "pct_sar_fallback"])

        for year in YEARS:
            ydir = aoi_dir / str(year)
            mndwi, _, _ = read_band_nan(ydir / "mndwi.tif")
            vv, _, _ = read_band_nan(ydir / "s1_vv_clean.tif")
            fused, _, _ = read_band_nan(ydir / "fused_water_confidence.tif")
            h, w = fused.shape

            opt_valid_grid = ~np.isnan(mndwi)
            sar_only_grid = np.isnan(mndwi) & (~np.isnan(vv)) & (~np.isnan(fused))

            for tid, r_arr, c_arr in transect_pixels:
                in_bounds = (r_arr >= 0) & (r_arr < h) & (c_arr >= 0) & (c_arr < w)
                r_v = r_arr[in_bounds]
                c_v = c_arr[in_bounds]
                if r_v.size == 0:
                    writer.writerow([tid, year, "", ""])
                    rows_written += 1
                    continue

                n_opt = int(opt_valid_grid[r_v, c_v].sum())
                n_sar = int(sar_only_grid[r_v, c_v].sum())
                denom = n_opt + n_sar
                if denom == 0:
                    pct_opt, pct_sar = "", ""
                else:
                    pct_opt = round(100.0 * n_opt / denom, 2)
                    pct_sar = round(100.0 * n_sar / denom, 2)
                    if abs((pct_opt + pct_sar) - 100.0) >= 1e-6:
                        raise AssertionError(
                            f"Row sum != 100.0 in {aoi} (transect_id={tid}, year={year}): "
                            f"pct_optical_weighted={pct_opt}, pct_sar_fallback={pct_sar}, sum={pct_opt + pct_sar}"
                        )
                writer.writerow([tid, year, pct_opt, pct_sar])
                rows_written += 1

    print(f"[{aoi}] Wrote {rows_written} rows -> {out_csv} ({out_csv.stat().st_size:,} bytes)")
    with out_csv.open("r", encoding="utf-8") as f:
        for _ in range(6):
            line = f.readline()
            if not line:
                break
            print(f"  {line.strip()}")
    with out_csv.open("r", encoding="utf-8") as f:
        f.readline()
        sar_samples = [ln.strip() for ln in f if not ln.strip().endswith(",0.0") and not ln.strip().endswith(",")]
        if sar_samples:
            print(f"  Sample cloud-fallback rows ({len(sar_samples)} total rows with SAR fallback > 0%):")
            for s in sar_samples[:5]:
                print(f"    {s}")
    return out_csv


if __name__ == "__main__":
    for aoi in AOIS:
        run_aoi(aoi)
