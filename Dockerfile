FROM python:3.13-slim

WORKDIR /apollo

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/segments.json ./data/segments.json
COPY data/cache/risk_ttb/segment_ttb_risk.geojson ./data/cache/risk_ttb/segment_ttb_risk.geojson
COPY data/cache/backtest/backtest_validation_report.json ./data/cache/backtest/backtest_validation_report.json
COPY data/cache/backtest/backtest_segment_metrics.csv ./data/cache/backtest/backtest_segment_metrics.csv
COPY data/cache/handoff/role2_handoff_manifest.json ./data/cache/handoff/role2_handoff_manifest.json
COPY models/apollo_risk.onnx ./models/apollo_risk.onnx
COPY fonts ./fonts
COPY config.yaml .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
