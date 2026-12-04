# Apollo - Role 3: Gov-Tech Backend

FastAPI backend for the pre-monsoon embankment triage tool.

## Run with Docker (offline)
docker compose up --build      # first time, needs internet
docker compose up              # after that, works offline

API docs: http://127.0.0.1:8000/docs

## Run without Docker
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload

## Main endpoints
- GET  /priority                    Top 15 ranked segments (with risk_score)
- GET  /priority/{segment_id}       One segment's details
- GET  /layers/segments             Map layer (GeoJSON)
- GET  /analytics/summary           Totals
- POST /verification                Log a field check (confirmed / false_positive)
- GET  /verification/stats          Counts and false-positive rate
- POST /recalibration/run           Update alert thresholds from field feedback
- GET  /recalibration/history       Log of threshold changes
- GET  /reports/brief?lang=en|bn|hi PDF brief in English, Bengali or Hindi
- GET  /model/scores                ONNX risk score for each segment

## Tests
pip install -r requirements-dev.txt
python -m pytest -v

## Notes
- Sample data and the ONNX model are placeholders for now. Replace
  data/segments.json and models/apollo_risk.onnx with the real files.
- Config and the random seed are in config.yaml.
- Sample responses for the frontend are in docs/samples.