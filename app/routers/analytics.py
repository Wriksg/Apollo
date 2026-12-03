from fastapi import APIRouter

from app.services.data_loader import SEGMENTS

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary")
def summary():
    return {
        "total_segments": len(SEGMENTS),
        "total_exposed_households": sum(s["exposed_households"] for s in SEGMENTS),
        "total_critical_facilities": sum(s["critical_facilities"] for s in SEGMENTS),
        "segments_breaching_within_24h": sum(
            1 for s in SEGMENTS if s["time_to_breach_hours"] <= 24
        ),
        "average_confidence": round(
            sum(s["confidence"] for s in SEGMENTS) / len(SEGMENTS), 2
        ),
    }