import json

from app.config import BASE_DIR, settings


def load_segments():
    path = BASE_DIR / settings["data_folder"] / "segments.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Loaded once when the server starts, so every request is fast
SEGMENTS = load_segments()