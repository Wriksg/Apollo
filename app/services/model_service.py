from fastapi import HTTPException
import numpy as np
import onnxruntime as ort

from app.config import BASE_DIR, settings
from app.services.data_loader import SEGMENTS

MODEL_PATH = BASE_DIR / settings["model_path"]
FEATURES = [
    "time_to_breach_hours",
    "exposed_households",
    "critical_facilities",
    "confidence",
]

# Loaded once at startup, not on every request
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name


def predict(rows):
    if not rows:
        return []
    x = np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float32)
    if not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail='Feature values must be finite float32')
    out = session.run(None, {INPUT_NAME: x})[0]
    if not np.isfinite(out).all():
        raise HTTPException(status_code=422, detail='Non-finite model score')
    return [round(float(v), 3) for v in out.flatten()]


# Scores for every segment are computed once, so requests are instant
SCORES = dict(zip([s["segment_id"] for s in SEGMENTS], predict(SEGMENTS)))