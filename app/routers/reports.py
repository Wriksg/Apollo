from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.config import settings
from app.routers.priority import rank
from app.services.data_loader import SEGMENTS
from app.services.pdf_report import build_pdf
from app.services.recalibration import current_thresholds

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/brief")
def download_brief(lang: str = "en"):
    if lang not in settings["languages"]:
        raise HTTPException(status_code=400, detail="lang must be one of en, bn, hi")
    top = rank(SEGMENTS)[: settings["top_n"]]
    rows = [{"rank": i + 1, **s} for i, s in enumerate(top)]
    threshold = current_thresholds()["high_risk"]
    try:
        pdf_bytes = build_pdf(lang, rows, threshold)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Font file missing: {e}")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="apollo_brief_{lang}.pdf"'},
    )