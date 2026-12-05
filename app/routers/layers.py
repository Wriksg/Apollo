from fastapi import APIRouter

from app.services.data_loader import SEGMENTS

router = APIRouter(prefix="/layers", tags=["layers"])


def risk_level(hours):
    if hours <= 24:
        return "critical"
    if hours <= 72:
        return "high"
    return "moderate"


def build_geojson():
    features = []
    for s in SEGMENTS:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
            "properties": {
                "segment_id": s["segment_id"],
                "river": s["river"],
                "time_to_breach_hours": s["time_to_breach_hours"],
                "risk_level": risk_level(s["time_to_breach_hours"]),
            },
        })
    return {"type": "FeatureCollection", "features": features}


# Built once at startup, so every request is instant
GEOJSON = build_geojson()


@router.get("/segments")
def segments_layer():
    return GEOJSON