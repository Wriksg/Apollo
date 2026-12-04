import os
import json
import numpy as np
import rasterio
import pystac_client
import planetary_computer
import odc.stac
import rioxarray
import traceback
from aoi_config import SECONDARY_AOI
from stac_client import STAC_URL

# Re-use your existing functions for Part 4
def compute_index(band1, band2):
    numerator = band1 - band2
    denominator = band1 + band2
    with np.errstate(invalid='ignore', divide='ignore'):
        index = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=(denominator != 0))
    return index

def load_raster(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.meta.copy()

def write_raster(path, data, meta):
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(data, 1)

def get_current_scl_zero_pct(year):
    path = f"data/cache/secondary_aoi/{year}/s2_SCL.tif"
    if not os.path.exists(path): return 100.0
    with rasterio.open(path) as src:
        scl = src.read(1)
        c0 = np.sum((scl == 0) | np.isnan(scl))
        return (c0 / scl.size) * 100.0

def main():
    print("=== 1 & 2. FIXING PART 2 SCENE SELECTION & DOWNLOADING ===")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    bbox = SECONDARY_AOI["bbox"]
    aoi = "secondary_aoi"
    
    manifest_path = f"data/cache/{aoi}/manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    print(f"{'Year':<6} | {'Old Scene ID':<65} | {'Old 0%':<7} || {'New Scene ID':<65} | {'New 0%'}")
    print("-" * 165)
    
    for year in range(2019, 2027):
        old_id = manifest["scenes"][str(year)]["s2"]["id"]
        old_pct = get_current_scl_zero_pct(year)
        
        # 1. Search and sort by cloud cover
        end_date = "2026-12-02" if year == 2026 else f"{year}-12-31"
        search = client.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{year}-10-01/{end_date}")
        items = list(search.items())
        items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100.0))
        
        best_item = None
        best_pct = 100.0
        
        # Check spatial coverage first (SCL==0 < 5%)
        for item in items:
            try:
                ds = odc.stac.stac_load([item], bands=["SCL"], bbox=bbox, crs="EPSG:32645", resolution=10, patch_url=planetary_computer.sign)
                scl = ds["SCL"].squeeze().values
                pct = (np.sum((scl == 0) | np.isnan(scl)) / scl.size) * 100.0
                
                if pct < 5.0:
                    best_item = item
                    best_pct = pct
                    break # First one with <5% gap is our winner because they are sorted by lowest cloud!
            except Exception:
                continue
                
        if best_item and best_item.id != old_id:
            # Re-download the good scene
            ds = odc.stac.stac_load([best_item], bands=["B03", "B04", "B08", "B11", "SCL"], bbox=bbox, crs="EPSG:32645", resolution=10, patch_url=planetary_computer.sign)
            year_dir = f"data/cache/{aoi}/{year}"
            
            for band in ["B03", "B04", "B08", "B11", "SCL"]:
                band_arr = ds[band].squeeze()
                if band == "SCL":
                    band_arr.rio.write_nodata(0, inplace=True)
                band_arr.rio.to_raster(os.path.join(year_dir, f"s2_{band}.tif"))
                
            manifest["scenes"][str(year)]["s2"]["id"] = best_item.id
            manifest["scenes"][str(year)]["s2"]["cloud_cover"] = best_item.properties.get('eo:cloud_cover', 100)
            
            print(f"{year:<6} | {old_id:<65} | {old_pct:>6.2f}% || {best_item.id:<65} | {best_pct:>6.2f}% (SWAPPED)")
        else:
            print(f"{year:<6} | {old_id:<65} | {old_pct:>6.2f}% || {'KEEPING CURRENT':<65} | {best_pct:>6.2f}%")
            
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== 3 & 4. RE-RUNNING PARTS 3 AND 4 WITH ASSERTIONS ===")
    print(f"{'Year':<6} | {'S2-Masked (Part 3)':<20} | {'SAR-Fallback (Part 4)':<20} | {'Status'}")
    print("-" * 75)
    
    for year in range(2019, 2027):
        in_dir = f"data/cache/{aoi}/{year}"
        out_dir = f"data/processed/{aoi}/{year}"
        
        try:
            # --- PART 3: PREPROCESS ---
            b03, meta = load_raster(f"{in_dir}/s2_B03.tif")
            b04, _ = load_raster(f"{in_dir}/s2_B04.tif")
            b08, _ = load_raster(f"{in_dir}/s2_B08.tif")
            b11, _ = load_raster(f"{in_dir}/s2_B11.tif")
            scl, _ = load_raster(f"{in_dir}/s2_SCL.tif")
            
            # THE REPORTING FIX: Include 0 in the mask and count it accurately
            is_masked = np.isin(scl, [1, 3, 8, 9, 10, 0])
            reported_mask_pct = (np.sum(is_masked) / scl.size) * 100.0
            
            b03[is_masked] = np.nan
            b04[is_masked] = np.nan
            b08[is_masked] = np.nan
            b11[is_masked] = np.nan
            
            write_raster(f"{out_dir}/s2_B03_clean.tif", b03, meta)
            write_raster(f"{out_dir}/s2_B04_clean.tif", b04, meta)
            write_raster(f"{out_dir}/s2_B08_clean.tif", b08, meta)
            write_raster(f"{out_dir}/s2_B11_clean.tif", b11, meta)
            
            # THE ASSERTION FIX: Verify saved file NaN count matches reported count
            check_b03, _ = load_raster(f"{out_dir}/s2_B03_clean.tif")
            actual_nan_pct = (np.sum(np.isnan(check_b03)) / check_b03.size) * 100.0
            
            assert abs(reported_mask_pct - actual_nan_pct) < 1e-4, \
                f"BUG: Reported {reported_mask_pct:.2f}% masked but saved file has {actual_nan_pct:.2f}% NaNs!"
                
            # --- PART 4: FUSION ---
            vv_db, _ = load_raster(f"{out_dir}/s1_vv_clean.tif")
            
            mndwi = compute_index(b03, b11)
            ndvi = compute_index(b08, b04)
            
            opt_nan_mask = np.isnan(mndwi)
            sar_fallback_pct = (np.sum(opt_nan_mask) / mndwi.size) * 100.0
            
            sar_prob = np.clip((-10.0 - vv_db) / 10.0, 0.0, 1.0)
            sar_prob[np.isnan(vv_db)] = np.nan
            
            opt_prob = np.clip((mndwi * 2.0) + 0.5, 0.0, 1.0)
            
            fused_conf = np.copy(opt_prob)
            valid_opt = ~opt_nan_mask
            fused_conf[valid_opt] = (0.7 * opt_prob[valid_opt]) + (0.3 * sar_prob[valid_opt])
            fused_conf[opt_nan_mask] = sar_prob[opt_nan_mask]
            
            write_raster(f"{out_dir}/mndwi.tif", mndwi, meta)
            write_raster(f"{out_dir}/ndvi.tif", ndvi, meta)
            write_raster(f"{out_dir}/sar_water_prob.tif", sar_prob, meta)
            write_raster(f"{out_dir}/fused_water_confidence.tif", fused_conf, meta)
            
            status = "PASS (Aligned)" if abs(reported_mask_pct - sar_fallback_pct) < 0.01 else "FAIL (Mismatch)"
            print(f"{year:<6} | {reported_mask_pct:>18.2f}% | {sar_fallback_pct:>18.2f}% | {status}")
            
        except Exception as e:
            print(f"{year:<6} | ERROR: {e}")

if __name__ == "__main__":
    main()
