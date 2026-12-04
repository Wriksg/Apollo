import os
import json
import glob

def main():
    print("=== AUDIT PART 2: CACHE VERIFICATION ===\n")

    # 1. Download Errors Log
    print("--- 1. DOWNLOAD ERRORS LOG ---")
    error_log_path = "data/cache/download_errors.log"
    error_lines = []
    if os.path.exists(error_log_path):
        with open(error_log_path, "r") as f:
            error_lines = [line.strip() for line in f if line.strip()]
    
    if not error_lines:
        print("EMPTY — no errors logged")
    else:
        for line in error_lines:
            print(line)

    # 2. Manifest Reading (Table)
    print("\n--- 2. MANIFEST S2 CLOUD COVER TABLE ---")
    aois = ["primary_aoi", "secondary_aoi"]
    degraded_records = []
    
    print(f"{'AOI':<15} | {'Year':<5} | {'Cloud Cover':<12} | {'Status'}")
    print("-" * 55)
    
    for aoi in aois:
        manifest_path = os.path.join("data/cache", aoi, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
                
            scenes = manifest.get("scenes", {})
            for year, data in sorted(scenes.items()):
                s2_data = data.get("s2")
                if s2_data:
                    cc = s2_data.get("cloud_cover", 100.0)
                    is_degraded = cc >= 60.0
                    status = "DEGRADED" if is_degraded else "OK"
                    if is_degraded:
                        degraded_records.append(f"{aoi.upper()} - {year} ({cc:.2f}%)")
                    print(f"{aoi:<15} | {year:<5} | {cc:>6.2f}%      | {status}")
        else:
            print(f"Manifest missing for {aoi}")

    # 3. TIFF File Sizes
    print("\n--- 3. TIFF FILE SIZE CHECK ---")
    all_tifs = glob.glob("data/cache/*/*/*.tif")
    suspicious_files = []
    
    for tif in sorted(all_tifs):
        size_kb = os.path.getsize(tif) / 1024.0
        alert = ""
        if size_kb < 50:
            alert = " *** SUSPICIOUSLY SMALL — check for empty clip ***"
            suspicious_files.append(tif)
        print(f"{tif}: {size_kb:.2f} KB{alert}")

    # 4. Final Summary
    print("\n=== FINAL CLEAN SUMMARY ===")
    print(f"Non-empty error log lines: {len(error_lines)}")
    if error_lines:
        for e in error_lines:
            print(f"  - {e}")
        
    print(f"\nDegraded years (S2 cloud cover >= 60%): {len(degraded_records)}")
    if degraded_records:
        for d in degraded_records:
            print(f"  - {d}")
        
    print(f"\nSuspiciously small files (<50 KB): {len(suspicious_files)}")
    if suspicious_files:
        for s in suspicious_files:
            print(f"  - {s}")

if __name__ == "__main__":
    main()
