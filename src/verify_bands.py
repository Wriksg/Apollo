import pystac_client
import planetary_computer
from aoi_config import PRIMARY_AOI
from stac_client import search_collection, STAC_URL

def main():
    print("Connecting to Planetary Computer STAC API...")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    # 1. Sentinel-2 Validation
    print("\n--- Verifying Sentinel-2 L2A Bands ---")
    s2_items = search_collection(client, PRIMARY_AOI["bbox"], "sentinel-2-l2a", "2019-10-01", "2019-12-31")
    if s2_items:
        s2_item = s2_items[0]
        s2_assets = list(s2_item.assets.keys())
        print(f"Full Sentinel-2 Assets: {s2_assets}")
        print(f"Has B03 (Green): {'B03' in s2_assets}")
        print(f"Has B04 (Red): {'B04' in s2_assets}")
        print(f"Has B08 (NIR): {'B08' in s2_assets}")
        print(f"Has B11 (SWIR1): {'B11' in s2_assets}")
        print(f"Has SCL (Scene Classification): {'SCL' in s2_assets}")
    else:
        print("No Sentinel-2 items found to verify.")

    # 2. Sentinel-1 Validation
    print("\n--- Verifying Sentinel-1 RTC Bands ---")
    s1_items = search_collection(client, PRIMARY_AOI["bbox"], "sentinel-1-rtc", "2019-07-01", "2019-09-30")
    if s1_items:
        s1_item = s1_items[0]
        s1_assets = list(s1_item.assets.keys())
        print(f"Full Sentinel-1 Assets: {s1_assets}")
        print(f"Has vv: {'vv' in s1_assets}")
        print(f"Has vh: {'vh' in s1_assets}")
    else:
        print("No Sentinel-1 items found to verify.")

if __name__ == "__main__":
    main()
