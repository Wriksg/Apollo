import os
import json
import traceback
import glob
from datetime import datetime, timezone
import pystac_client
import planetary_computer
import odc.stac
import rioxarray
import rasterio
import xarray as xr
from aoi_config import PRIMARY_AOI, SECONDARY_AOI
from stac_client import STAC_URL

def log_error(msg):
    with open("data/cache/download_errors.log", "a") as f:
        f.write(msg + "\n")

def get_best_s2_scene(client, bbox, year):
    start_date = f"{year}-10-01"
    end_date = f"{year}-12-31" if year < 2026 else "2026-12-02"
    search = client.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start_date}/{end_date}")
    items = list(search.items())
    if not items:
        return None
    # Sort by cloud cover (lowest first)
    items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100.0))
    return items[0]

def get_best_s1_scene(client, bbox, year):
    # Selection Rule: Pick the scene closest to the MIDDLE date of the peak-monsoon window (Aug 15)
    start_date = f"{year}-07-01"
    end_date = f"{year}-09-30"
    target_date = datetime(year, 8, 15, tzinfo=timezone.utc)
    
    for col in ["sentinel-1-rtc", "sentinel-1-grd"]:
        search = client.search(collections=[col], bbox=bbox, datetime=f"{start_date}/{end_date}")
        items = list(search.items())
        if items:
            # Sort by absolute time difference from August 15th of that year
            items.sort(key=lambda x: abs((x.datetime - target_date).total_seconds()))
            return items[0], col
    return None, None

def main():
    print("Initializing STAC Client for Downloads...")
    client = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    
    # Load part1 audit as reference per instructions (even though we run fresh searches)
    audit_file = "data/cache/part1_stac_audit.json"
    if os.path.exists(audit_file):
        with open(audit_file, "r") as f:
            _ = json.load(f)
            print(f"Reference audit loaded from {audit_file}")
    
    aois = {"primary_aoi": PRIMARY_AOI, "secondary_aoi": SECONDARY_AOI}
    years = range(2019, 2027)
    
    expected_files = len(aois) * len(years) * 7 # (5 S2 + 2 S1 bands)
    written_files = 0
    failed_files = 0

    # Ensure log is clean for this run
    if os.path.exists("data/cache/download_errors.log"):
        os.remove("data/cache/download_errors.log")

    for aoi_key, aoi_data in aois.items():
        print(f"\n================ PROCESSING {aoi_key.upper()} ================")
        aoi_dir = os.path.join("data/cache", aoi_key)
        os.makedirs(aoi_dir, exist_ok=True)
        
        manifest = {"aoi_name": aoi_data["name"], "crs": "EPSG:32645", "scenes": {}}
        
        for year in years:
            year_dir = os.path.join(aoi_dir, str(year))
            os.makedirs(year_dir, exist_ok=True)
            manifest["scenes"][year] = {"s2": None, "s1": None}
            
            # --- SENTINEL-2 ---
            try:
                best_s2 = get_best_s2_scene(client, aoi_data["bbox"], year)
                if best_s2:
                    cc = best_s2.properties.get('eo:cloud_cover', 100)
                    print(f"\nSelected S2 for {year}: {best_s2.id} (Cloud Cover: {cc:.2f}%)")
                    if cc >= 60:
                        print(f"\033[93mDEGRADED: best available is {cc:.2f}% cloud\033[0m")
                    
                    manifest["scenes"][year]["s2"] = {
                        "id": best_s2.id,
                        "date": best_s2.datetime.isoformat(),
                        "cloud_cover": cc
                    }
                    
                    # Download and Clip via odc.stac
                    ds_s2 = odc.stac.stac_load(
                        [best_s2],
                        bands=["B03", "B04", "B08", "B11", "SCL"],
                        bbox=aoi_data["bbox"],
                        crs="EPSG:32645",
                        resolution=10,
                        patch_url=planetary_computer.sign
                    )
                    
                    for band in ["B03", "B04", "B08", "B11", "SCL"]:
                        print(f"[{year}] [{aoi_key}] [S2] [{band}] downloading...", end="", flush=True)
                        try:
                            out_path = os.path.join(year_dir, f"s2_{band}.tif")
                            band_arr = ds_s2[band].squeeze()
                            # Handle SCL (uint8) specifically to avoid nan conversion issues in xarray/rioxarray
                            if band == "SCL":
                                band_arr.rio.write_nodata(0, inplace=True)
                            band_arr.rio.to_raster(out_path)
                            
                            size_mb = os.path.getsize(out_path) / (1024*1024)
                            shape = f"{band_arr.shape[0]}x{band_arr.shape[1]}"
                            print(f" done ({size_mb:.2f} MB, shape {shape})")
                            written_files += 1
                        except Exception as e:
                            print(f" FAILED!")
                            err_msg = f"{year} | {aoi_key} | S2 | {band} | {str(e)}"
                            log_error(err_msg)
                            failed_files += 1
                else:
                    print(f"\n[{year}] [{aoi_key}] [S2] No scenes found in STAC!")
                    failed_files += 5
            except Exception as e:
                print(f"\n[{year}] [{aoi_key}] [S2] Entire STAC load failed: {e}")
                traceback.print_exc()
                log_error(f"{year} | {aoi_key} | S2 | ALL_BANDS | {str(e)}")
                failed_files += 5
            
            # --- SENTINEL-1 ---
            try:
                best_s1, s1_col = get_best_s1_scene(client, aoi_data["bbox"], year)
                if best_s1:
                    print(f"\nSelected S1 ({s1_col}) for {year}: {best_s1.id} (Closest to Aug 15)")
                    
                    manifest["scenes"][year]["s1"] = {
                        "id": best_s1.id,
                        "date": best_s1.datetime.isoformat(),
                        "collection": s1_col
                    }
                    
                    # Download and Clip via odc.stac
                    ds_s1 = odc.stac.stac_load(
                        [best_s1],
                        bands=["vv", "vh"],
                        bbox=aoi_data["bbox"],
                        crs="EPSG:32645",
                        resolution=10,
                        patch_url=planetary_computer.sign
                    )
                    
                    for band in ["vv", "vh"]:
                        print(f"[{year}] [{aoi_key}] [S1] [{band}] downloading...", end="", flush=True)
                        try:
                            out_path = os.path.join(year_dir, f"s1_{band}.tif")
                            band_arr = ds_s1[band].squeeze()
                            band_arr.rio.to_raster(out_path)
                            
                            size_mb = os.path.getsize(out_path) / (1024*1024)
                            shape = f"{band_arr.shape[0]}x{band_arr.shape[1]}"
                            print(f" done ({size_mb:.2f} MB, shape {shape})")
                            written_files += 1
                        except Exception as e:
                            print(f" FAILED!")
                            err_msg = f"{year} | {aoi_key} | S1 | {band} | {str(e)}"
                            log_error(err_msg)
                            failed_files += 1
                else:
                    print(f"\n[{year}] [{aoi_key}] [S1] No scenes found in STAC!")
                    failed_files += 2
            except Exception as e:
                print(f"\n[{year}] [{aoi_key}] [S1] Entire STAC load failed: {e}")
                traceback.print_exc()
                log_error(f"{year} | {aoi_key} | S1 | ALL_BANDS | {str(e)}")
                failed_files += 2

        # Save manifest per AOI
        manifest_path = os.path.join(aoi_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    # --- OFFLINE VERIFICATION ---
    print("\n================ OFFLINE VERIFICATION ================")
    all_tifs = glob.glob("data/cache/*/*/*.tif")
    verify_success = 0
    verify_fail = 0
    
    for tif in sorted(all_tifs):
        try:
            with rasterio.open(tif) as src:
                crs = src.crs
                shape = src.shape
            print(f"[OK] {tif} | CRS: {crs} | Shape: {shape}")
            verify_success += 1
        except Exception as e:
            print(f"[FAIL] {tif} | Error: {e}")
            verify_fail += 1

    print("\n================ FINAL SUMMARY ================")
    print(f"Expected files: {expected_files}")
    print(f"Successfully written (download phase): {written_files}")
    print(f"Failed to write (download phase): {failed_files}")
    print(f"Successfully verified offline with rasterio: {verify_success}")
    print(f"Failed offline verification: {verify_fail}")

if __name__ == "__main__":
    main()
