import json
import numpy as np
import rasterio

def compute_index(band1, band2):
    numerator = band1 - band2
    denominator = band1 + band2
    with np.errstate(invalid='ignore', divide='ignore'):
        index = np.divide(
            numerator, denominator, 
            out=np.full_like(numerator, np.nan), 
            where=(denominator != 0)
        )
    return index

def main():
    aoi = "secondary_aoi"
    year = 2022
    
    print("=== 1. SHAPE/ALIGNMENT CHECK ===")
    s2_path = f"data/processed/{aoi}/{year}/s2_B03_clean.tif"
    s1_path = f"data/processed/{aoi}/{year}/s1_vv_clean.tif"
    
    with rasterio.open(s2_path) as s2_src:
        s2_b03 = s2_src.read(1)
        print(f"S2 B03: Shape={s2_src.shape}, CRS={s2_src.crs}")
        print(f"        Bounds={s2_src.bounds}")
        print(f"        Res={s2_src.res}")
        
    with rasterio.open(s1_path) as s1_src:
        s1_vv = s1_src.read(1)
        print(f"S1 VV : Shape={s1_src.shape}, CRS={s1_src.crs}")
        print(f"        Bounds={s1_src.bounds}")
        print(f"        Res={s1_src.res}")
        
    print("\n=== 2. CONFIRM THE BUG DIRECTLY ===")
    s2_b11_path = f"data/processed/{aoi}/{year}/s2_B11_clean.tif"
    with rasterio.open(s2_b11_path) as s11_src:
        s2_b11 = s11_src.read(1)
        
    # How many pixels are ACTUALLY NaN in the cloud mask?
    s2_true_nans = np.sum(np.isnan(s2_b03))
    total_pixels = s2_b03.size
    
    # What does the fallback logic currently trigger on?
    mndwi = compute_index(s2_b03, s2_b11)
    mndwi_nans = np.sum(np.isnan(mndwi))
    
    # Check for division by zero
    div_by_zero = np.sum((s2_b03 + s2_b11) == 0)
    
    print(f"Total Pixels in scene: {total_pixels}")
    print(f"True Cloud-Mask NaNs (s2_B03): {s2_true_nans} ({(s2_true_nans/total_pixels)*100:.2f}%)")
    print(f"Fallback-Trigger NaNs (MNDWI): {mndwi_nans} ({(mndwi_nans/total_pixels)*100:.2f}%)")
    print(f"Pixels where (Green + SWIR1) == 0: {div_by_zero} ({(div_by_zero/total_pixels)*100:.2f}%)")

    print("\n=== 3. 2019 CLIPPING REPORT (secondary_aoi) ===")
    try:
        report_path = f"data/processed/{aoi}/fusion_report.json"
        with open(report_path, "r") as f:
            report = json.load(f)
            r2019 = report.get("2019", {})
            print(json.dumps(r2019, indent=2))
    except Exception as e:
        print("Failed to read report:", e)

if __name__ == "__main__":
    main()
