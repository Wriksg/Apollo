import numpy as np
import rasterio

def analyze_sar(year, is_control=False):
    path = f"data/cache/primary_aoi/{year}/s1_vv.tif"
    print(f"\n--- Analyzing {year} {'(CONTROL)' if is_control else '(ANOMALY)'} ---")
    try:
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata_val = src.nodata
            
            total_pixels = data.size
            zeros = np.sum(data == 0)
            negs = np.sum(data < 0)
            nans = np.sum(np.isnan(data))
            
            print(f"File NoData Value (Metadata): {nodata_val}")
            print(f"Exactly 0.0: {zeros} pixels ({(zeros/total_pixels)*100:.2f}%)")
            print(f"Strictly < 0: {negs} pixels ({(negs/total_pixels)*100:.2f}%)")
            print(f"NaNs: {nans} pixels ({(nans/total_pixels)*100:.2f}%)")
            
            # Exclude 0, NaN, and Negatives for valid distribution percentiles
            valid_data = data[(data > 0) & (~np.isnan(data))]
            if valid_data.size > 0:
                p1, p5, p50, p95, p99 = np.percentile(valid_data, [1, 5, 50, 95, 99])
                print(f"Valid Linear Data Percentiles:")
                print(f"  1st: {p1:.6f} | 5th: {p5:.6f} | 50th: {p50:.6f} | 95th: {p95:.6f} | 99th: {p99:.6f}")
            else:
                print("NO VALID DATA FOUND!")
    except Exception as e:
        print(f"Failed to read {path}: {e}")

if __name__ == "__main__":
    print("=== SAR ANOMALY DIAGNOSTIC ===")
    for y in [2019, 2021, 2024]:
        analyze_sar(y, is_control=False)
    analyze_sar(2023, is_control=True)
