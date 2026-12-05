from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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




@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def show_config():
    return settings

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def serve_command_surface():
    return FileResponse(_INDEX_HTML)
