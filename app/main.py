from fastapi import FastAPI
from app.config import settings

app = FastAPI(title="Apollo")

@app.get("/")
def home():
    return {"message": "Apollo API is running"}

@app.get("/health")
def health():
    return {"status": "ok"}
@app.get("/config")
def show_config():
    return settings