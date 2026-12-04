import json
from pathlib import Path
import geopandas as gpd
import requests
from shapely.geometry import Point, LineString, Polygon

BANKLINE_PATH = Path("data/cache/bankline/eroding_segments.geojson")
OUT_DIR = Path("data/cache/osm")
RAW_JSON_PATH = OUT_DIR / "overpass_raw_2km.json"
ASSETS_GEOJSON_PATH = OUT_DIR / "rural_assets_2km.geojson"
SUMMARY_JSON_PATH = OUT_DIR / "asset_density_summary.json"

BUFFER_METERS = 2000.0
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def build_search_polygon_wgs84(bank_gdf: gpd.GeoDataFrame, buffer_m: float):
    if bank_gdf.empty:
        raise ValueError("Bankline GeoDataFrame is empty.")
    if bank_gdf.crs is None or not bank_gdf.crs.is_projected:
        raise ValueError(f"Expected projected CRS in meters, got: {bank_gdf.crs}")

    union_geom = bank_gdf.geometry.union_all()
    buffer_geom = union_geom.buffer(buffer_m)
    buf_gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[buffer_geom], crs=bank_gdf.crs)
    buf_wgs84 = buf_gdf.to_crs(epsg=4326)
    poly_wgs84 = buf_wgs84.geometry.iloc[0]
    minx, miny, maxx, maxy = poly_wgs84.bounds
    return buffer_geom, poly_wgs84, (miny, minx, maxy, maxx)


def query_overpass(bbox_latlon):
    south, west, north, east = bbox_latlon
    query = f"""
[out:json][timeout:180];
(
  nwr["building"~"^(yes|house|residential|detached|semidetached|apartments|terrace|hut)$"]({south},{west},{north},{east});
  nwr["amenity"="school"]({south},{west},{north},{east});
  nwr["amenity"~"^(clinic|hospital)$"]({south},{west},{north},{east});
  way["highway"~"^(primary|secondary|tertiary|unclassified|residential|track)$"]({south},{west},{north},{east});
);
out geom tags;
"""
    last_err = None
    import time
    headers = {"User-Agent": "ProjectApollo-Role2-Hydrology/1.0 (academic research)"}
    for idx, url in enumerate(OVERPASS_URLS):
        for attempt in range(2):
            try:
                resp = requests.post(url, data={"data": query}, headers=headers, timeout=200)
                if resp.status_code in (429, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                    resp.raise_for_status()
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("remark"):
                    raise RuntimeError(f"Overpass error remark: {payload['remark']}")
                return payload
            except Exception as exc:
                last_err = exc
                time.sleep(3)
        if idx < len(OVERPASS_URLS) - 1:
            time.sleep(3)
    raise RuntimeError(f"All Overpass endpoints failed. Last error: {last_err}")


def element_to_geometry(el):
    tags = el.get("tags", {})
    el_type = el.get("type")

    if el_type == "node" and "lat" in el and "lon" in el:
        return Point(el["lon"], el["lat"])

    if el_type == "way" and "geometry" in el:
        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"] if "lon" in pt and "lat" in pt]
        if len(coords) >= 2:
            if tags.get("building") and coords[0] == coords[-1] and len(coords) >= 4:
                return Polygon(coords)
            return LineString(coords)

    if "center" in el and "lat" in el["center"] and "lon" in el["center"]:
        return Point(el["center"]["lon"], el["center"]["lat"])

    return None


def classify_asset(tags: dict):
    amenity = tags.get("amenity", "")
    building = tags.get("building", "")
    highway = tags.get("highway", "")

    if amenity == "school":
        return "school"
    if amenity in {"clinic", "hospital"}:
        return "health_facility"
    if highway:
        return "road"
    if building:
        return "residential_building"
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank_gdf = gpd.read_file(BANKLINE_PATH)
    buffer_geom_utm, poly_wgs84, bbox_latlon = build_search_polygon_wgs84(bank_gdf, BUFFER_METERS)

    raw_data = query_overpass(bbox_latlon)
    RAW_JSON_PATH.write_text(json.dumps(raw_data, indent=2), encoding="utf-8")

    records = []
    for el in raw_data.get("elements", []):
        tags = el.get("tags", {})
        category = classify_asset(tags)
        if not category:
            continue
        geom = element_to_geometry(el)
        if geom is None or geom.is_empty:
            continue
        records.append({
            "osm_type": el.get("type"),
            "osm_id": el.get("id"),
            "asset_category": category,
            "name": tags.get("name"),
            "amenity": tags.get("amenity"),
            "building": tags.get("building"),
            "highway": tags.get("highway"),
            "surface": tags.get("surface"),
            "geometry": geom,
        })

    if records:
        assets_wgs84 = gpd.GeoDataFrame(records, crs="EPSG:4326")
        assets_wgs84 = assets_wgs84[assets_wgs84.geometry.intersects(poly_wgs84)].copy()
        assets_utm = assets_wgs84.to_crs(bank_gdf.crs)
        assets_utm = assets_utm[assets_utm.geometry.intersects(buffer_geom_utm)].copy()
    else:
        assets_utm = gpd.GeoDataFrame(
            columns=["osm_type", "osm_id", "asset_category", "name", "amenity", "building", "highway", "surface", "geometry"],
            crs=bank_gdf.crs,
        )

    buffer_area_km2 = float(buffer_geom_utm.area / 1e6)
    total_assets = int(len(assets_utm))
    asset_density_per_km2 = float(total_assets / buffer_area_km2) if buffer_area_km2 > 0 else 0.0
    assets_utm["asset_density_per_km2"] = asset_density_per_km2

    assets_utm.to_file(ASSETS_GEOJSON_PATH, driver="GeoJSON")

    counts_by_cat = assets_utm["asset_category"].value_counts().to_dict() if total_assets > 0 else {}
    summary = {
        "crs": str(bank_gdf.crs),
        "buffer_meters": BUFFER_METERS,
        "buffer_area_km2": round(buffer_area_km2, 4),
        "total_assets_within_2km": total_assets,
        "asset_density_per_km2": round(asset_density_per_km2, 4),
        "counts_by_category": counts_by_cat,
        "outputs": {
            "raw_overpass_json": str(RAW_JSON_PATH),
            "assets_geojson": str(ASSETS_GEOJSON_PATH),
        },
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
