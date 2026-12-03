import numpy as np
import rasterio
import matplotlib.pyplot as plt
import pystac_client
import planetary_computer
import odc.stac
from aoi_config import SECONDARY_AOI
from stac_client import STAC_URL

def main():
    aoi = "secondary_aoi"
    year = 2022
    
    print(f"=== 1. SCL CLASS BREAKDOWN ({aoi} {year}) ===")
    raw_scl_path = f"data/cache/{aoi}/{year}/s2_SCL.tif"
    clean_b03_path = f"data/processed/{aoi}/{year}/s2_B03_clean.tif"
    
    with rasterio.open(raw_scl_path) as src:
        scl = src.read(1)
        nodata_meta = src.nodata
        
    with rasterio.open(clean_b03_path) as src:
        b03 = src.read(1)
        
    total_pixels = scl.size
    
    unique, counts = np.unique(scl, return_counts=True)
    class_counts = dict(zip(unique, counts))
    
    scl_0 = class_counts.get(0, 0)
    scl_nan = np.sum(np.isnan(scl))
    mask_classes = [1, 3, 8, 9, 10]
    other_masked = sum(class_counts.get(c, 0) for c in mask_classes)
    
    print(f"Total Pixels: {total_pixels}")
    print(f"Metadata NoData Value: {nodata_meta}")
    print(f"Class 0 (NO_DATA): {scl_0} ({(scl_0/total_pixels)*100:.2f}%)")
    print(f"Actual NaNs in raw SCL: {scl_nan} ({(scl_nan/total_pixels)*100:.2f}%)")
    print(f"Cloud/Shadow (Classes 1,3,8,9,10): {other_masked} ({(other_masked/total_pixels)*100:.2f}%)")
    
    for k, v in class_counts.items():
        if k not in [0] + mask_classes and not np.isnan(k):
            print(f"  Valid Class {k}: {v} ({(v/total_pixels)*100:.2f}%)")
            
    # Figure out exactly what overlaps with B03 NaNs
    b03_nans = np.isnan(b03)
    scl_0_mask = (scl == 0) | np.isnan(scl)
    overlap = np.sum(scl_0_mask & b03_nans)
    
    print(f"\nOverlap: Pixels that are BOTH (SCL==0 or NaN) AND B03==NaN: {overlap}")
    if (scl_0 + scl_nan) > 0:
        print(f"         ({(overlap/(scl_0 + scl_nan))*100:.2f}% of SCL missing pixels)")

    print("\n=== 2. VISUALIZE THE GAP ===")
    plt.figure(figsize=(6, 6))
    plt.imshow(scl_0_mask, cmap='gray', vmin=0, vmax=1)
    plt.title(f"{year} SCL==0 Mask (White=NoData, Black=Valid)")
    plt.axis('off')
    
    out_png = f"data/processed/nodata_gap_{aoi}_{year}.png"
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {out_png}")

    print("\n=== 3. CHECK FOR BETTER ALTERNATE SCENE ===")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    bbox = SECONDARY_AOI["bbox"]
    
    search = client.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-10-01/{year}-12-31"
    )
    items = list(search.items())
    print(f"Found {len(items)} candidates in {year}. Checking SCL coverage...")
    
    for idx, item in enumerate(items):
        try:
            ds = odc.stac.stac_load(
                [item], bands=["SCL"], bbox=bbox, crs="EPSG:32645", resolution=10, patch_url=planetary_computer.sign
            )
            item_scl = ds["SCL"].squeeze().values
            
            c0 = np.sum((item_scl == 0) | np.isnan(item_scl))
            pct_0 = (c0 / item_scl.size) * 100.0
            
            c_cloud = np.sum(np.isin(item_scl, [1, 3, 8, 9, 10]))
            pct_cloud = (c_cloud / item_scl.size) * 100.0
            
            date_str = item.datetime.strftime("%Y-%m-%d")
            
            marker = ""
            if pct_0 == 0 and pct_cloud < 10:
                marker = " <-- EXCELLENT CANDIDATE"
            elif pct_0 > 30:
                marker = " <-- BAD SWATHE COVERAGE"
                
            print(f"  {idx+1}. {item.id} | Date: {date_str} | SCL==0: {pct_0:5.2f}% | Cloud: {pct_cloud:5.2f}%{marker}")
            
        except Exception as e:
            print(f"  {idx+1}. {item.id} | Failed to load: {e}")

if __name__ == "__main__":
    main()
