import os
import json
import traceback
import pystac_client
import planetary_computer
from aoi_config import PRIMARY_AOI
from stac_client import search_collection, STAC_URL

def main():
    print("Connecting to Planetary Computer STAC API...")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    audit_results = {
        "aoi_configs": {"primary": PRIMARY_AOI},
        "queries": []
    }

    windows = [
        {"col": "sentinel-2-l2a", "start": "2019-10-01", "end": "2019-12-31"},
        {"col": "sentinel-2-l2a", "start": "2026-10-01", "end": "2026-12-02"},
        {"col": "sentinel-1-rtc", "start": "2019-07-01", "end": "2019-09-30"},
        {"col": "sentinel-1-rtc", "start": "2026-07-01", "end": "2026-09-30"},
    ]

    RED = "\033[91m"
    RESET = "\033[0m"

    for w in windows:
        col = w["col"]
        print(f"\n--- Querying {col} from {w['start']} to {w['end']} ---")
        
        items = []
        used_col = col
        
        try:
            items = search_collection(client, PRIMARY_AOI["bbox"], col, w["start"], w["end"])
        except Exception as e:
            print(f"{RED}ERROR during {col} search:{RESET}")
            traceback.print_exc()
            if col == "sentinel-1-rtc":
                print("Attempting fallback to sentinel-1-grd...")
                used_col = "sentinel-1-grd"
                try:
                    items = search_collection(client, PRIMARY_AOI["bbox"], used_col, w["start"], w["end"])
                except Exception as e2:
                    print(f"{RED}ERROR during fallback {used_col} search:{RESET}")
                    traceback.print_exc()
                    items = []
            else:
                items = []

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
            
            print(f" ID: {item.id} | Date: {item.datetime} | Cloud Cover: {cloud_cover}% | Assets: {assets[:6]}...")
            
            query_data["items"].append({
                "id": item.id,
                "datetime": item.datetime.isoformat(),
                "cloud_cover": cloud_cover,
                "assets": assets
            })

            if "sentinel-2" in used_col and cloud_cover is not None and cloud_cover < 60:
                usable_s2 += 1
        
        if "sentinel-2" in used_col:
            if usable_s2 == 0:
                print(f"{RED}[ALERT] ZERO USABLE SENTINEL-2 SCENES FOUND FOR THIS WINDOW! (<60% CLOUD){RESET}")
            else:
                print(f"-> Usable S2 scenes (<60% cloud cover): {usable_s2}")
        elif len(items) == 0:
            print(f"{RED}[ALERT] ZERO SENTINEL-1 SCENES FOUND FOR THIS WINDOW!{RESET}")

        audit_results["queries"].append(query_data)

    os.makedirs("data/cache", exist_ok=True)
    out_path = "data/cache/part1_stac_audit.json"
    with open(out_path, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\nAudit complete. Results saved to {out_path}")

if __name__ == "__main__":
    main()
