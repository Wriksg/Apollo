from fastapi import APIRouter

from app.services.data_loader import SEGMENTS
from app.services.db import run
from app.services.recalibration import current_thresholds, recalibrate

router = APIRouter(prefix="/recalibration", tags=["recalibration"])


@router.get("/thresholds")
def get_thresholds():
    return current_thresholds()


@router.post("/run")
def run_recalibration():
    return recalibrate()


@router.get("/history")
def history():
    return run("SELECT * FROM recalibrations ORDER BY id DESC", fetch=True)


@router.get("/alerts")
def active_alerts():
    t = current_thresholds()
    alerts = [s for s in SEGMENTS if s["confidence"] >= t["high_risk"]]
    return {
        "threshold_used": t["high_risk"],
        "alert_count": len(alerts),
        "alerts": alerts,
    }