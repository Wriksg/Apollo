FROM python:3.13-slim

WORKDIR /apollo

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/segments.json ./data/segments.json
COPY data/cache/risk_ttb/segment_ttb_risk.geojson ./data/cache/risk_ttb/segment_ttb_risk.geojson
COPY models/apollo_risk.onnx ./models/apollo_risk.onnx
COPY fonts ./fonts
COPY config.yaml .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
