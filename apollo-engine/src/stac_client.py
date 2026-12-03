import os
import json
import pystac_client
import planetary_computer
from aoi_config import PRIMARY_AOI, SECONDARY_AOI

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

def search_collection(client, aoi_bbox, collection, start_date, end_date):
    time_range = f"{start_date}/{end_date}"
    search = client.search(
        collections=[collection],
        bbox=aoi_bbox,
        datetime=time_range
    )
    return list(search.items())

def main():
    print("Connecting to Planetary Computer STAC API...")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    audit_results = {
        "aoi_configs": {"primary": PRIMARY_AOI, "secondary": SECONDARY_AOI},
        "queries": []
    }

    # Time windows to test (Note: Today is Dec 2, 2026, so the 2026 Post-Monsoon window will fetch Oct 1 - Dec 2)
    windows = [
        {"col": "sentinel-2-l2a", "start": "2019-10-01", "end": "2019-12-31"},
        {"col": "sentinel-2-l2a", "start": "2026-10-01", "end": "2026-12-31"},
        {"col": "sentinel-1-rtc", "start": "2019-07-01", "end": "2019-09-30"},
        {"col": "sentinel-1-rtc", "start": "2026-07-01", "end": "2026-09-30"},
    ]

    for w in windows:
        col = w["col"]
        print(f"\n--- Querying {col} from {w['start']} to {w['end']} ---")
        
        try:
            items = search_collection(client, PRIMARY_AOI["bbox"], col, w["start"], w["end"])
            used_col = col
        except Exception as e:
            print(f"Error querying {col}: {e}")
            if col == "sentinel-1-rtc":
                print("Attempting fallback to sentinel-1-grd...")
                used_col = "sentinel-1-grd"
                items = search_collection(client, PRIMARY_AOI["bbox"], used_col, w["start"], w["end"])
            else:
                raise e

        print(f"Found {len(items)} items in {used_col}.")
        
        query_data = {
            "collection": used_col,
            "date_range": f"{w['start']}/{w['end']}",
            "item_count": len(items),
            "items": []
        }
        
        usable_s2 = 0
        for item in items:
            assets = list(item.assets.keys())
            cloud_cover = item.properties.get("eo:cloud_cover")
            
            print(f" ID: {item.id} | Date: {item.datetime} | Cloud Cover: {cloud_cover}%")
            
            # Asset validation
            if "sentinel-2" in used_col:
                missing = {"B03", "B04", "B08", "B11", "SCL"} - set(assets)
                if cloud_cover is not None and cloud_cover < 60:
                    usable_s2 += 1
            else:
                # Planetary computer S1 RTC typically uses lowercase 'vv' and 'vh'
                missing = {"vv", "vh"} - set(assets) 
                
            if missing:
                print(f"    [WARNING] Missing expected assets: {missing}")

            query_data["items"].append({
                "id": item.id,
                "datetime": item.datetime.isoformat(),
                "cloud_cover": cloud_cover,
                "assets": assets
            })
        
        if "sentinel-2" in used_col:
            print(f"-> Usable S2 scenes (<60% cloud cover): {usable_s2}")
            if usable_s2 == 0:
                print(f"    [ALERT] No usable Sentinel-2 scenes found! We may need to widen the date range.")
        elif len(items) == 0:
            print(f"    [ALERT] No Sentinel-1 scenes found!")

        audit_results["queries"].append(query_data)

    # Save output without downloading imagery
    os.makedirs("data/cache", exist_ok=True)
    out_path = "data/cache/part1_stac_audit.json"
    with open(out_path, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\nAudit complete. Results saved safely to {out_path}")

if __name__ == "__main__":
    main()
    