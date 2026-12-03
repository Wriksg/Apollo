import math

def haversine(lon1, lat1, lon2, lat2):
    R = 6371.0 # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

PRIMARY_AOI = {
    "name": "Manikchak_Malda_WB",
    # Centroid: 25.06°N, 87.90°E
    "bbox": [87.8257, 24.9926, 87.9743, 25.1274],
    "comment": "Covers Manikchak block, Malda district, West Bengal. Critical Ganga river erosion hotspot."
}

SECONDARY_AOI = {
    "name": "Sahibganj_Jharkhand",
    # Centroid: 25.25°N, 87.65°E
    "bbox": [87.5755, 25.1826, 87.7245, 25.3174],
    "comment": "Covers Sahibganj block, Jharkhand. Upstream continuity of the Ganga-Padma system."
}

def verify_dimensions(aoi):
    minx, miny, maxx, maxy = aoi["bbox"]
    width_km = haversine(minx, miny, maxx, miny)
    height_km = haversine(minx, miny, minx, maxy)
    print(f"[{aoi['name']}] BBox: {aoi['bbox']}")
    print(f" -> Dimensions: {width_km:.2f} km width x {height_km:.2f} km height\n")

if __name__ == "__main__":
    print("--- AOI Configuration Sanity Check ---")
    verify_dimensions(PRIMARY_AOI)
    verify_dimensions(SECONDARY_AOI)