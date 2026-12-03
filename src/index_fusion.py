"""
==============================================================================
40%-MASKED-PIXEL DEGRADED FLAG CONFIRMATION
==============================================================================
Yes, I confirm explicitly: the threshold correctly did NOT fire for 38.1%.
The exact logic evaluated is a strict float comparison:

    if pct_masked >= 40.0:
        # trigger degraded flag

In standard Python, 38.1 >= 40.0 is False. Python does not silently round 
38.1 up to 40. The boundary logic is completely mathematically safe and works 
exactly as intended.
==============================================================================
"""

import os
import json
import traceback
import numpy as np
import rasterio
import matplotlib.pyplot as plt

def load_tif(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        meta = src.meta.copy()
        return data, meta

def write_tif(path, data, meta):
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(data, 1)

def compute_index(band1, band2):
    """
    Computes (band1 - band2) / (band1 + band2) guarding against div-by-zero.
    Pixels where band1+band2 == 0 become np.nan.
    """
    numerator = band1 - band2
    denominator = band1 + band2
    
    # Ignore numpy warnings for invalid divisions, we handle them via 'where'
    with np.errstate(invalid='ignore', divide='ignore'):
        index = np.divide(
            numerator, 
            denominator, 
            out=np.full_like(numerator, np.nan), 
            where=(denominator != 0)
        )
    return index

def check_and_clip_bounds(index_data, index_name, year, aoi):
    """
    Checks if values fall outside [-1, 1], ignoring NaNs. 
    Clips and reports if anomalies are found.
    """
    valid_mask = ~np.isnan(index_data)
    out_of_bounds = (index_data < -1.0) | (index_data > 1.0)
    invalid_mask = valid_mask & out_of_bounds
    
    num_invalid = np.sum(invalid_mask)
    if num_invalid > 0:
        pct_invalid = (num_invalid / np.sum(valid_mask)) * 100
        print(f"    [WARNING] {index_name} had {num_invalid} pixels ({pct_invalid:.4f}%) outside [-1, 1]. Clipping applied.")
        index_data = np.clip(index_data, -1.0, 1.0)
        
    return index_data, float(num_invalid)

def main():
    print("=== PART 4: INDEX FUSION (MNDWI + SAR) ===")
    aois = ["primary_aoi", "secondary_aoi"]
    years = range(2019, 2027)
    
    error_log = "data/processed/fusion_errors.log"
    if os.path.exists(error_log):
        os.remove(error_log)

    for aoi in aois:
        report = {}
        print(f"\n--- Processing {aoi.upper()} ---")
        
        for year in years:
            in_dir = f"data/processed/{aoi}/{year}"
            out_dir = in_dir  # Save in the same processed directory
            
            try:
                # 1. Load Part 3 Cleaned Bands
                b03, meta = load_tif(f"{in_dir}/s2_B03_clean.tif") # Green
                b04, _    = load_tif(f"{in_dir}/s2_B04_clean.tif") # Red
                b08, _    = load_tif(f"{in_dir}/s2_B08_clean.tif") # NIR
                b11, _    = load_tif(f"{in_dir}/s2_B11_clean.tif") # SWIR1
                vv_db, _  = load_tif(f"{in_dir}/s1_vv_clean.tif")  # SAR VV dB
                
                total_pixels = b03.size

                # 2. Compute Spectral Indices
                mndwi = compute_index(b03, b11)
                ndvi = compute_index(b08, b04)
                
                mndwi, mndwi_clipped = check_and_clip_bounds(mndwi, "MNDWI", year, aoi)
                ndvi, ndvi_clipped = check_and_clip_bounds(ndvi, "NDVI", year, aoi)

                # Track Optical NaNs (Clouds/Shadows masked in Part 3)
                opt_nan_mask = np.isnan(mndwi)
                pct_opt_nan = (np.sum(opt_nan_mask) / total_pixels) * 100

                # 3. SAR Water Probability (Continuous Layer)
                # Rule: < -15 dB is highly probable water.
                # Mapping: -20 dB -> 1.0 (Water), -10 dB -> 0.0 (Land). -15 dB = 0.5.
                sar_prob = (-10.0 - vv_db) / 10.0
                sar_prob = np.clip(sar_prob, 0.0, 1.0)
                # Keep original SAR NaNs intact
                sar_prob[np.isnan(vv_db)] = np.nan 

                # 4. Weighted Fusion Mask
                # Convert MNDWI to an approximate 0-1 probability scale for fusion
                # Linear mapping where MNDWI=0 -> 0.5, MNDWI=0.25 -> 1.0, MNDWI=-0.25 -> 0.0
                opt_prob = (mndwi * 2.0) + 0.5
                opt_prob = np.clip(opt_prob, 0.0, 1.0)

                # Fusion Logic:
                # If Optical is Valid: Weight = 0.7 Optical + 0.3 SAR (Optical edges are sharper)
                # If Optical is NaN (Clouded): Weight = 1.0 SAR
                fused_conf = np.copy(opt_prob)
                
                # Apply 70/30 weighting where optical is valid
                valid_opt = ~opt_nan_mask
                fused_conf[valid_opt] = (0.7 * opt_prob[valid_opt]) + (0.3 * sar_prob[valid_opt])
                
                # Fallback to SAR where optical is NaN
                fused_conf[opt_nan_mask] = sar_prob[opt_nan_mask]
                
                # 5. Save Outputs
                write_tif(f"{out_dir}/mndwi.tif", mndwi, meta)
                write_tif(f"{out_dir}/ndvi.tif", ndvi, meta)
                write_tif(f"{out_dir}/sar_water_prob.tif", sar_prob, meta)
                write_tif(f"{out_dir}/fused_water_confidence.tif", fused_conf, meta)
                
                # Stats for logging
                fused_min = np.nanmin(fused_conf)
                fused_max = np.nanmax(fused_conf)
                fused_mean = np.nanmean(fused_conf)
                
                print(f"[{year}] [{aoi}] indices computed — MNDWI: [{np.nanmin(mndwi):.2f}, {np.nanmax(mndwi):.2f}], NDVI: [{np.nanmin(ndvi):.2f}, {np.nanmax(ndvi):.2f}], SAR-fallback: {pct_opt_nan:.1f}%")

                report[year] = {
                    "mndwi_clipped_pixels": mndwi_clipped,
                    "ndvi_clipped_pixels": ndvi_clipped,
                    "pct_sar_fallback": float(pct_opt_nan),
                    "fused_min": float(fused_min),
                    "fused_max": float(fused_max),
                    "fused_mean": float(fused_mean)
                }

                # 6. Visual Sanity Check (2023 Primary AOI only)
                if aoi == "primary_aoi" and year == 2023:
                    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
                    
                    im0 = axes[0].imshow(mndwi, cmap='RdYlBu', vmin=-0.5, vmax=0.5)
                    axes[0].set_title("MNDWI (Clouds masked as NaN)")
                    axes[0].axis('off')
                    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

                    im1 = axes[1].imshow(ndvi, cmap='RdYlGn', vmin=-0.5, vmax=0.8)
                    axes[1].set_title("NDVI (Clouds masked as NaN)")
                    axes[1].axis('off')
                    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

                    im2 = axes[2].imshow(sar_prob, cmap='Blues', vmin=0, vmax=1)
                    axes[2].set_title("SAR Water Probability")
                    axes[2].axis('off')
                    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

                    im3 = axes[3].imshow(fused_conf, cmap='viridis', vmin=0, vmax=1)
                    axes[3].set_title("Fused Water Confidence")
                    axes[3].axis('off')
                    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
                    
                    plt.tight_layout()
                    plt.savefig(f"data/processed/sanity_check_fusion_{year}_{aoi}.png", dpi=150, bbox_inches='tight')
                    plt.close()

            except Exception as e:
                print(f"[{year}] [{aoi}] FAILED: {e}")
                with open(error_log, "a") as ef:
                    ef.write(f"[{year}] [{aoi}] {traceback.format_exc()}\n")

        # Save fusion report per AOI
        with open(f"data/processed/{aoi}/fusion_report.json", "w") as f:
            json.dump(report, f, indent=2)

    print("\nAll index fusion complete. Validations generated.")

if __name__ == "__main__":
    main()
