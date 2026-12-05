import json
import logging

logger = logging.getLogger(__name__)
from pyproj import Transformer
from shapely.geometry import shape

from app.config import BASE_DIR, settings

_TO_WGS84 = Transformer.from_crs("EPSG:32645", "EPSG:4326", always_xy=True)


def load_segments():
    role2_path = BASE_DIR / settings["data_folder"] / "cache" / "risk_ttb" / "segment_ttb_risk.geojson"
    if not role2_path.exists():
        fallback = BASE_DIR / settings["data_folder"] / "segments.json"
        with open(fallback, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(role2_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    features = sorted(
        gj.get("features", []),
        key=lambda feat: int(feat.get("properties", {}).get("priority_rank", 10**9)),
    )

    segments = []
    for feat in features:
        props = feat.get("properties", {})
        geom = shape(feat["geometry"])
        mid = geom.interpolate(0.5, normalized=True) if geom.length > 0 else geom.centroid
        lon, lat = _TO_WGS84.transform(mid.x, mid.y)

        ttb_years = float(props.get("ttb_years", 0.0))
        p = props.get("mk_p_value")
        if p is None:
            logger.warning("Missing 'mk_p_value' on %s; defaulting uncertainty=0.2", props.get("unit_id"))
            uncertainty = 0.2
        else:
            # Lower p-value = statistically stronger erosion trend = lower uncertainty.
            # Clamp p into [0.0001, 0.5] before scaling so uncertainty stays in a sane [0.05, 0.5] band.
            p_clamped = max(0.0001, min(0.5, float(p)))
            uncertainty = round(0.05 + 0.45 * (p_clamped / 0.5), 3)
        confidence = round(max(0.0, min(1.0, 1.0 - uncertainty)), 3)

        segments.append({
            "segment_id": props["unit_id"],
            "river": props.get("river") or props.get("parent_segment_id", "Unknown"),
            "time_to_breach_hours": round(ttb_years * 8760.0, 1),
            "exposed_households": int(props["exposed_households"]) if props.get("exposed_households") is not None else 0,
            "critical_facilities": int(props["critical_facilities"]) if props.get("critical_facilities") is not None else 0,
            "confidence": confidence,
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            # Preserve Role 2 real hydrology & risk attributes
            "unit_id": props["unit_id"],
            "parent_segment_id": props.get("parent_segment_id"),
            "d_min_m": props.get("d_min_m"),
            "v_s_m_per_yr": props.get("v_s_m_per_yr"),
            "mk_p_value": props.get("mk_p_value"),
            "ttb_years": ttb_years,
            "asset_density_local_km2": props.get("asset_density_local_km2"),
            "low_hand_area_km2": props.get("low_hand_area_km2"),
            "composite_risk_score": props.get("composite_risk_score"),
            "is_pre_monsoon_emergency": props.get("is_pre_monsoon_emergency"),
            "alert_level": props.get("alert_level"),
            "priority_rank": props.get("priority_rank"),
            "source": props.get("source"),
        })

    return segments


# Loaded once when the server starts, so every request is fast
SEGMENTS = load_segments()
