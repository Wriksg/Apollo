import os
import json
import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import LineString
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk
from skimage.measure import label, regionprops, find_contours

def load_raster(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.meta.copy(), src.transform, src.crs

def pixel_to_spatial(contour, transform):
    rows, cols = contour[:, 0], contour[:, 1]
    xs = transform.c + cols * transform.a + rows * transform.b
    ys = transform.f + cols * transform.d + rows * transform.e
    return np.column_stack((xs, ys))

def main():
    print("\n=== PART 5: CORRECTED BANKLINE SELECTION (PRIMARY AOI) ===")
    aoi = "primary_aoi"
    years = range(2019, 2027)
    out_dir = f"data/processed/{aoi}"
    report = {}
    
    for year in years:
        fused_path = f"{out_dir}/{year}/fused_water_confidence.tif"
        if not os.path.exists(fused_path): continue
            
        fused_conf, meta, transform, crs = load_raster(fused_path)
        valid_mask = ~np.isnan(fused_conf)
        valid_data = fused_conf[valid_mask]
        
        thresh = threshold_otsu(valid_data)
        binary_water = np.zeros_like(fused_conf, dtype=bool)
        binary_water[valid_mask] = (fused_conf[valid_mask] > thresh)
        binary_water = closing(binary_water, disk(3))
        
        labeled = label(binary_water)
        props = regionprops(labeled)
        props.sort(key=lambda x: x.area, reverse=True)
        main_mask = (labeled == props[0].label)
        
        # Extract and sort contours by raw vertex count
        raw_contours = find_contours(main_mask.astype(float), 0.5)
        raw_contours.sort(key=len, reverse=True)
        raw_count = len(raw_contours)
        
        kept = []
        discarded = []
        
        if raw_count > 0:
            kept.append(raw_contours[0]) # Always keep the absolute longest
            
            if raw_count > 1:
                # Keep 2nd longest ONLY if it's substantial (e.g. >20% of the longest)
                if len(raw_contours[1]) > 0.2 * len(raw_contours[0]):
                    kept.append(raw_contours[1])
                    discarded = raw_contours[2:]
                else:
                    discarded = raw_contours[1:]
                    
        # Convert to Geometries & compute real lengths (meters)
        kept_lines = []
        kept_lengths = []
        for c in kept:
            coords = pixel_to_spatial(c, transform)
            if len(coords) >= 2:
                line = LineString(coords)
                kept_lines.append(line)
                kept_lengths.append(round(line.length, 1))
                
        # Label left/right based on centroid X coordinate (West vs East)
        labels = []
        if len(kept_lines) == 2:
            x0 = kept_lines[0].centroid.x
            x1 = kept_lines[1].centroid.x
            if x0 < x1:
                labels = ["west_bank", "east_bank"]
            else:
                labels = ["east_bank", "west_bank"]
        elif len(kept_lines) == 1:
            labels = ["main_channel"]
            
        # Get lengths of top 3 discarded for report
        top_discarded_lengths = []
        for c in discarded[:3]:
            coords = pixel_to_spatial(c, transform)
            if len(coords) >= 2:
                top_discarded_lengths.append(round(LineString(coords).length, 1))

        # Save to GeoJSON
        if kept_lines:
            gdf = gpd.GeoDataFrame(geometry=kept_lines, crs=crs)
            gdf['year'] = year
            gdf['bank_label'] = labels
            gdf['length_m'] = kept_lengths
            gdf.to_file(f"{out_dir}/{year}/bankline.geojson", driver="GeoJSON")
            
        report[year] = {
            "raw_contour_count": raw_count,
            "kept_contour_count": len(kept_lines),
            "kept_contour_lengths_m": kept_lengths,
            "discarded_contour_count": len(discarded),
            "top_discarded_lengths_m": top_discarded_lengths,
            "saved_labels": labels
        }
        
        print(f"[{year}] Kept {len(kept_lines)} of {raw_count} contours | Labels: {labels}")

    with open(f"{out_dir}/bankline_report.json", "w") as f:
        json.dump(report, f, indent=2)
        
    print("\n=== DETAILED REPORT (2019 & 2023) ===")
    print("2019:", json.dumps(report.get(2019, {}), indent=2))
    print("2023:", json.dumps(report.get(2023, {}), indent=2))

if __name__ == "__main__":
    main()
