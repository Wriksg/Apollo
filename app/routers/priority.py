from fastapi import APIRouter, HTTPException

from app.config import settings
from app.services.data_loader import SEGMENTS
from app.services.model_service import SCORES

router = APIRouter(prefix="/priority", tags=["priority"])


def rank(segments):
    # Soonest breach first, then more households, more facilities, higher confidence
    return sorted(
        segments,
        key=lambda s: (
            s["time_to_breach_hours"],
            -s["exposed_households"],
            -s["critical_facilities"],
            -s["confidence"],
        ),
    )


@router.get("")
def priority_queue():
    top = rank(SEGMENTS)[: settings["top_n"]]
    return [
        {"rank": i + 1, **s, "risk_score": SCORES.get(s["segment_id"])}
        for i, s in enumerate(top)
    ]
    


@router.get("/{segment_id}")
def segment_detail(segment_id: str):
    for s in SEGMENTS:
        if s["segment_id"] == segment_id:
            return s
    raise HTTPException(status_code=404, detail="Segment not found")