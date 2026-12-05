import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
out = Path("docs/samples")
out.mkdir(parents=True, exist_ok=True)

for name, url in {
    "priority": "/priority",
    "segment": f"/priority/{client.get('/priority').json()[0]['segment_id']}",
    "layers_segments": "/layers/segments",
    "analytics_summary": "/analytics/summary",
    "model_info": "/model/info",
    "thresholds": "/recalibration/thresholds",
}.items():
    resp = client.get(url)
    if resp.status_code != 200:
        raise SystemExit(f"{url} returned {resp.status_code}")
    (out / f"{name}.json").write_text(
        json.dumps(resp.json(), indent=2), encoding="utf-8"
    )
    print("saved", name)