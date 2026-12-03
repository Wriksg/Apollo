from fastapi import FastAPI

from app.config import settings
from app.routers import analytics, layers, priority, verification
from app.services.db import init_db

app = FastAPI(title="Apollo")

init_db()

app.include_router(priority.router)
app.include_router(layers.router)
app.include_router(analytics.router)
app.include_router(verification.router)


@app.get("/")
def home():
    return {"message": "Apollo API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def show_config():
    return settings