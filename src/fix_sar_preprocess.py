import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

def lee_filter_nan_aware(img, size=5):
    """
    A 5x5 Lee filter that safely ignores NaN NoData pixels without spreading 
    the NaNs to neighboring valid pixels.
    """
    valid_mask = ~np.isnan(img)
    
    # Calculate how many valid pixels are actually in each 5x5 window
    window_valid_count = uniform_filter(valid_mask.astype(float), size, mode='constant', cval=0.0)
    # Avoid div-by-zero where there are no valid pixels at all
    window_valid_count_safe = np.where(window_valid_count == 0, 1.0, window_valid_count)
    
    # Zero out NaNs for the convolution math
    img_zeroed = np.nan_to_num(img, nan=0.0)
    
    # Calculate local mean, ignoring NaNs
    img_mean = uniform_filter(img_zeroed, size, mode='constant', cval=0.0) / window_valid_count_safe
    
    # Calculate local variance, ignoring NaNs
    img_sqr_zeroed = np.nan_to_num(img**2, nan=0.0)
    img_sqr_mean = uniform_filter(img_sqr_zeroed, size, mode='constant', cval=0.0) / window_valid_count_safe
    img_var = np.maximum(img_sqr_mean - img_mean**2, 0.0)
    
    # Overall scene variance (excluding NaNs)
    overall_var = np.nanvar(img)
    
    # Lee weighting
    weighting = img_var / (img_var + overall_var + 1e-12)
    filtered = img_mean + weighting * (img - img_mean)
    
    # Restore the original NaNs
    filtered[~valid_mask] = np.nan
    return filtered

def load_tif(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.meta.copy()

def write_tif(path, data, meta):
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(data, 1)

def main():
    print("=== SURGICAL SAR FIX (Primary AOI: 2019, 2021, 2024) ===")
    years = [2019, 2021, 2024]
    aoi = "primary_aoi"
    
    for year in years:
        print(f"\n--- Fixing {year} ---")
        in_dir = f"data/cache/{aoi}/{year}"
        out_dir = f"data/processed/{aoi}/{year}"
        
        try:
            # Load Raw
            vv, meta = load_tif(f"{in_dir}/s1_vv.tif")
            vh, _ = load_tif(f"{in_dir}/s1_vh.tif")
            
            total_pixels = vv.size
            
            # FIX: Mask values <= 0 (like -32768.0) as NaN strictly BEFORE filtering
            nodata_mask_vv = (vv <= 0)
            nodata_mask_vh = (vh <= 0)
            
            vv[nodata_mask_vv] = np.nan
            vh[nodata_mask_vh] = np.nan
            
            masked_pct = (np.sum(nodata_mask_vv) / total_pixels) * 100
            print(f"Masked NoData (<= 0): {masked_pct:.2f}% of scene")
            
            # Apply NaN-Aware Lee Filter
            vv_filt = lee_filter_nan_aware(vv, 5)
            vh_filt = lee_filter_nan_aware(vh, 5)
            
            # Convert to dB (ignoring NaNs)
            with np.errstate(invalid='ignore', divide='ignore'):
                vv_db = 10 * np.log10(vv_filt)
                vh_db = 10 * np.log10(vh_filt)
            
            # Save clean outputs
            write_tif(f"{out_dir}/s1_vv_clean.tif", vv_db, meta)
            write_tif(f"{out_dir}/s1_vh_clean.tif", vh_db, meta)
            
            # Re-verify stats
            vv_min = np.nanmin(vv_db)
            vv_max = np.nanmax(vv_db)
            vv_mean = np.nanmean(vv_db)
            
            print(f"NEW SAR VV dB range: [{vv_min:.2f} to {vv_max:.2f}], mean: {vv_mean:.2f} dB")
            
        except Exception as e:
            print(f"Error fixing {year}: {e}")

if __name__ == "__main__":
    main()
