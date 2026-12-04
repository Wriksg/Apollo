import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import pystac_client
import planetary_computer
import odc.stac
from aoi_config import PRIMARY_AOI
from stac_client import STAC_URL

def main():
    years = [2019, 2021, 2024]
    aoi = "primary_aoi"
    bbox = PRIMARY_AOI["bbox"]
    
    print("=== 1. SPATIAL VISUALIZATION ===")
    os.makedirs("data/processed", exist_ok=True)
    
    for year in years:
        path = f"data/cache/{aoi}/{year}/s1_vv.tif"
        if os.path.exists(path):
            with rasterio.open(path) as src:
                vv = src.read(1)
                
            # White (1) for valid data, Black (0) for NoData / invalid
            valid_mask = (vv > 0) & (~np.isnan(vv))
            
            plt.figure(figsize=(6, 6))
            plt.imshow(valid_mask, cmap='gray', vmin=0, vmax=1)
            plt.title(f"{year} Valid Data Mask (White=Valid, Black=NoData)")
            plt.axis('off')
            
            out_png = f"data/processed/nodata_mask_{year}_primary.png"
            plt.savefig(out_png, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[{year}] Spatial mask saved to {out_png}")
        else:
            print(f"[{year}] Error: File not found {path}")

    print("\n=== 2. ALTERNATE SCENE CHECK (STAC) ===")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    
    for year in years:
        print(f"\n--- Scanning candidate scenes for {year} (Jul 1 - Sep 30) ---")
        search = client.search(collections=["sentinel-1-rtc"], bbox=bbox, datetime=f"{year}-07-01/{year}-09-30")
        items = list(search.items())
        
        if not items:
            search = client.search(collections=["sentinel-1-grd"], bbox=bbox, datetime=f"{year}-07-01/{year}-09-30")
            items = list(search.items())
            
        print(f"Found {len(items)} candidates. Downloading mini-clips to check coverage...")
        
        for idx, item in enumerate(items):
            try:
                ds = odc.stac.stac_load(
                    [item], bands=["vv"], bbox=bbox, crs="EPSG:32645", resolution=10, patch_url=planetary_computer.sign
                )
                vv_data = ds["vv"].squeeze().values
                
                total = vv_data.size
                invalid = np.sum((vv_data <= 0) | np.isnan(vv_data))
                invalid_pct = (invalid / total) * 100.0
                
                date_str = item.datetime.strftime("%Y-%m-%d")
                
                # Flag the one we are likely currently using based on high invalid %
                marker = ""
                if invalid_pct > 30:
                    marker = " <-- CURRENTLY SELECTED / BAD COVERAGE"
                elif invalid_pct == 0:
                    marker = " <-- PERFECT COVERAGE"
                    
                print(f"  {idx+1}. {item.id} | Date: {date_str} | Invalid: {invalid_pct:5.2f}%{marker}")
                
            except Exception as e:
                print(f"  {idx+1}. {item.id} | Failed to load: {e}")

if __name__ == "__main__":
    main()
