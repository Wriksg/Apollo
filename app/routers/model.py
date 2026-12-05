from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services.model_service import FEATURES, INPUT_NAME, MODEL_PATH, SCORES, predict

router = APIRouter(prefix="/model", tags=["model"])


class Features(BaseModel):
    time_to_breach_hours: float = Field(ge=0)
    exposed_households: float = Field(ge=0)
    critical_facilities: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


@router.get("/info")
def info():
    return {
        "model_file": MODEL_PATH.name,
        "input_name": INPUT_NAME,
        "features": FEATURES,
        "segments_scored": len(SCORES),
    }


@router.get("/scores")
def scores():
    return SCORES


@router.post("/predict")
def predict_one(f: Features):
    return {"risk_score": predict([f.model_dump()])[0]}