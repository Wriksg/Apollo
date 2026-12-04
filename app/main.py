from fastapi import FastAPI

from app.config import settings
from app.routers import (
    analytics,
    layers,
    model,
    priority,
    recalibration,
    reports,
    verification,
)
from app.services.db import init_db
from app.services.recalibration import init_recal_table

app = FastAPI(title="Apollo")

init_db()
init_recal_table()

app.include_router(priority.router)
app.include_router(layers.router)
app.include_router(analytics.router)
app.include_router(verification.router)
app.include_router(recalibration.router)
app.include_router(reports.router)
app.include_router(model.router)


@app.get("/")
def home():
    return {"message": "Apollo API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def show_config():
    return settings