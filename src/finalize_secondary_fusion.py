import os
import numpy as np
import rasterio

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

def main():
    print("=== FINALIZING PARTS 3 & 4 (SECONDARY AOI) ===")
    print(f"{'Year':<6} | {'S2-Masked %':<15} | {'Assertion Status':<18} | {'SAR-Fallback %':<15}")
    print("-" * 65)
    
    aoi = "secondary_aoi"
    
    for year in range(2019, 2027):
        in_dir = f"data/cache/{aoi}/{year}"
        out_dir = f"data/processed/{aoi}/{year}"
        os.makedirs(out_dir, exist_ok=True)
        
        try:
            # --- PART 3: PREPROCESS ---
            b03, meta = load_raster(f"{in_dir}/s2_B03.tif")
            b04, _ = load_raster(f"{in_dir}/s2_B04.tif")
            b08, _ = load_raster(f"{in_dir}/s2_B08.tif")
            b11, _ = load_raster(f"{in_dir}/s2_B11.tif")
            scl, _ = load_raster(f"{in_dir}/s2_SCL.tif")
            
            # THE FIX: Explicitly include np.isnan(scl) to catch native NoData pixels
            is_masked = np.isin(scl, [1, 3, 8, 9, 10, 0]) | np.isnan(scl)
            reported_mask_pct = (np.sum(is_masked) / scl.size) * 100.0
            
            b03[is_masked] = np.nan
            b04[is_masked] = np.nan
            b08[is_masked] = np.nan
            b11[is_masked] = np.nan
            
            write_raster(f"{out_dir}/s2_B03_clean.tif", b03, meta)
            write_raster(f"{out_dir}/s2_B04_clean.tif", b04, meta)
            write_raster(f"{out_dir}/s2_B08_clean.tif", b08, meta)
            write_raster(f"{out_dir}/s2_B11_clean.tif", b11, meta)
            
            # THE ASSERTION
            check_b03, _ = load_raster(f"{out_dir}/s2_B03_clean.tif")
            actual_nan_pct = (np.sum(np.isnan(check_b03)) / check_b03.size) * 100.0
            
            if abs(reported_mask_pct - actual_nan_pct) > 1e-4:
                assertion_status = f"FAIL ({actual_nan_pct:.2f}%)"
            else:
                assertion_status = "PASS"
                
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
            
            print(f"{year:<6} | {reported_mask_pct:>13.2f}% | {assertion_status:<18} | {sar_fallback_pct:>13.2f}%")
            
        except Exception as e:
            print(f"{year:<6} | ERROR: {e}")

if __name__ == "__main__":
    main()
