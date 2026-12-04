import os
import json
import traceback
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

def lee_filter(img, size=5):
    img_mean = uniform_filter(img, (size, size))
    img_sqr_mean = uniform_filter(img**2, (size, size))
    img_variance = img_sqr_mean - img_mean**2
    overall_variance = np.var(img)
    img_weights = img_variance / (img_variance + overall_variance + 1e-12)
    return img_mean + img_weights * (img - img_mean)

def load_tif(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.meta.copy()

def write_tif(path, data, meta):
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(data, 1)

def main():
    print("=== PART 3: FULL CLOUD & SPECKLE CLEANUP ===")
    aois = ["primary_aoi", "secondary_aoi"]
    years = range(2019, 2027)
    
    os.makedirs("data/processed", exist_ok=True)
    error_log = "data/processed/preprocess_errors.log"
    if os.path.exists(error_log): 
        os.remove(error_log)
    
    report = {}

    for aoi in aois:
        print(f"\n--- Processing {aoi.upper()} ---")
        report[aoi] = {}
        for year in years:
            in_dir = f"data/cache/{aoi}/{year}"
            out_dir = f"data/processed/{aoi}/{year}"
            os.makedirs(out_dir, exist_ok=True)
            
            try:
                # 1. Optical (S2) Masking
                b03, meta_opt = load_tif(f"{in_dir}/s2_B03.tif")
                b04, _ = load_tif(f"{in_dir}/s2_B04.tif")
                b08, _ = load_tif(f"{in_dir}/s2_B08.tif")
                b11, _ = load_tif(f"{in_dir}/s2_B11.tif")
                scl, _ = load_tif(f"{in_dir}/s2_SCL.tif")
                
                is_cloud = np.isin(scl, [1, 3, 8, 9, 10, 0])
                cloud_pct = (np.sum(is_cloud) / is_cloud.size) * 100.0
                
                b03[is_cloud] = np.nan
                b04[is_cloud] = np.nan
                b08[is_cloud] = np.nan
                b11[is_cloud] = np.nan
                
                write_tif(f"{out_dir}/s2_B03_clean.tif", b03, meta_opt)
                write_tif(f"{out_dir}/s2_B04_clean.tif", b04, meta_opt)
                write_tif(f"{out_dir}/s2_B08_clean.tif", b08, meta_opt)
                write_tif(f"{out_dir}/s2_B11_clean.tif", b11, meta_opt)
                
                # 2. SAR (S1) Filtering & dB Conversion
                vv, meta_sar = load_tif(f"{in_dir}/s1_vv.tif")
                vh, _ = load_tif(f"{in_dir}/s1_vh.tif")
                
                vv = np.clip(vv, 1e-7, None)
                vh = np.clip(vh, 1e-7, None)
                
                vv_filt = lee_filter(vv, 5)
                vh_filt = lee_filter(vh, 5)
                
                vv_db = 10 * np.log10(vv_filt)
                vh_db = 10 * np.log10(vh_filt)
                
                write_tif(f"{out_dir}/s1_vv_clean.tif", vv_db, meta_sar)
                write_tif(f"{out_dir}/s1_vh_clean.tif", vh_db, meta_sar)
                
                vv_min, vv_max, vv_mean = np.nanmin(vv_db), np.nanmax(vv_db), np.nanmean(vv_db)
                
                print(f"[{year}] [{aoi}] DONE — S2 masked: {cloud_pct:.1f}% | SAR VV dB range: [{vv_min:.1f}, {vv_max:.1f}, mean: {vv_mean:.1f}]")
                
                report[aoi][year] = {
                    "s2_masked_pct": float(cloud_pct),
                    "sar_vv_db_mean": float(vv_mean)
                }

                # Sanity check plot generation (run inline)
                if aoi == "primary_aoi" and year == 2023:
                    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
                    
                    s2_raw = np.dstack((
                        load_tif(f"{in_dir}/s2_B08.tif")[0]/3000.,
                        load_tif(f"{in_dir}/s2_B04.tif")[0]/3000.,
                        load_tif(f"{in_dir}/s2_B03.tif")[0]/3000.
                    ))
                    s2_raw = np.clip(s2_raw, 0, 1)
                    axes[0,0].imshow(s2_raw)
                    axes[0,0].set_title("Raw S2 (B08/B04/B03)")
                    axes[0,0].axis('off')
                    
                    s2_clean = np.copy(s2_raw)
                    s2_clean[is_cloud] = np.nan
                    axes[0,1].imshow(s2_clean)
                    axes[0,1].set_title("Clean S2 (Clouds Masked)")
                    axes[0,1].axis('off')
                    
                    vv_raw_db = 10 * np.log10(np.clip(load_tif(f"{in_dir}/s1_vv.tif")[0], 1e-7, None))
                    axes[1,0].imshow(vv_raw_db, cmap='gray', vmin=-25, vmax=0)
                    axes[1,0].set_title("Raw S1 VV (dB)")
                    axes[1,0].axis('off')
                    
                    axes[1,1].imshow(vv_db, cmap='gray', vmin=-25, vmax=0)
                    axes[1,1].set_title("Lee Filtered S1 VV (dB)")
                    axes[1,1].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig("data/processed/sanity_check_2023_primary.png", dpi=150, bbox_inches='tight')
                    plt.close()
                    
            except Exception as e:
                print(f"[{year}] [{aoi}] FAILED: {e}")
                with open(error_log, "a") as ef:
                    ef.write(f"[{year}] [{aoi}] {traceback.format_exc()}\n")

    with open("data/processed/preprocess_report.json", "w") as f:
        json.dump(report, f, indent=2)
        
    print("\nAll preprocessing complete. Report saved to data/processed/preprocess_report.json")

if __name__ == "__main__":
    main()
