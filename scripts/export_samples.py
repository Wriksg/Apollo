import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
out = Path("docs/samples")
out.mkdir(parents=True, exist_ok=True)

for name, url in {
    "priority": "/priority",
    "segment": "/priority/SEG-001",
    "layers_segments": "/layers/segments",
    "analytics_summary": "/analytics/summary",
    "model_info": "/model/info",
    "thresholds": "/recalibration/thresholds",
}.items():
    (out / f"{name}.json").write_text(
        json.dumps(client.get(url).json(), indent=2), encoding="utf-8"
    )
    print("saved", name)