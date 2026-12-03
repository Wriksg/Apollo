from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.data_loader import SEGMENTS
from app.services.db import run

router = APIRouter(prefix="/verification", tags=["verification"])


class VerificationIn(BaseModel):
    segment_id: str
    engineer_name: str
    result: Literal["confirmed", "false_positive"]
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    notes: str = ""


@router.post("")
def submit_verification(v: VerificationIn):
    if not any(s["segment_id"] == v.segment_id for s in SEGMENTS):
        raise HTTPException(status_code=404, detail="Unknown segment_id")
    run(
        "INSERT INTO verifications "
        "(segment_id, engineer_name, result, lat, lon, notes, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            v.segment_id,
            v.engineer_name,
            v.result,
            v.lat,
            v.lon,
            v.notes,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    return {"status": "saved"}


@router.get("")
def list_verifications():
    return run("SELECT * FROM verifications ORDER BY id DESC", fetch=True)


@router.get("/stats")
def verification_stats():
    rows = run("SELECT result, COUNT(*) AS n FROM verifications GROUP BY result", fetch=True)
    counts = {r["result"]: r["n"] for r in rows}
    confirmed = counts.get("confirmed", 0)
    false_pos = counts.get("false_positive", 0)
    total = confirmed + false_pos
    return {
        "total": total,
        "confirmed": confirmed,
        "false_positive": false_pos,
        "false_positive_rate": round(false_pos / total, 2) if total else 0,
    }