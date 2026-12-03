import json
import pystac_client
import planetary_computer
import odc.stac
import rioxarray  # <-- THE MISSING IMPORT
from aoi_config import PRIMARY_AOI
from stac_client import STAC_URL

def main():
    print("=== SWAPPING BAD SAR SCENES ===")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    
    # The exact perfect-coverage scenes we identified
    replacements = {
        2019: "S1A_IW_GRDH_1SDV_20190820T000353_20190820T000418_028645_033DC3_rtc",
        2021: "S1A_IW_GRDH_1SDV_20210821T000405_20210821T000430_039320_04A4B9_rtc",
        2024: "S1A_IW_GRDH_1SDV_20240817T000412_20240817T000437_055245_06BC09_rtc"
    }
    
    manifest_path = "data/cache/primary_aoi/manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    for year, item_id in replacements.items():
        print(f"\nFetching perfect-coverage scene {item_id} for {year}...")
        search = client.search(collections=["sentinel-1-rtc", "sentinel-1-grd"], ids=[item_id])
        item = list(search.items())[0]
        
        ds = odc.stac.stac_load(
            [item], bands=["vv", "vh"], bbox=PRIMARY_AOI["bbox"],
            crs="EPSG:32645", resolution=10, patch_url=planetary_computer.sign
        )
        
        for band in ["vv", "vh"]:
            out_path = f"data/cache/primary_aoi/{year}/s1_{band}.tif"
            ds[band].squeeze().rio.to_raster(out_path)
            print(f"  -> Overwrote {out_path}")
            
        # Update manifest so there's a record of the swap
        manifest["scenes"][str(year)]["s1"] = {
            "id": item.id,
            "date": item.datetime.isoformat(),
            "collection": item.collection_id,
            "note": "Manually swapped due to swath edge in original selection"
        }
        
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print("\nSUCCESS: Bad scenes purged and replaced.")

if __name__ == "__main__":
    main()
