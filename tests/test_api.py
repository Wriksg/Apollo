import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import db
from app.services.data_loader import SEGMENTS
from app.services.recalibration import init_recal_table

client = TestClient(app)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    # Each test gets a fresh empty database, so real data is never touched
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    init_recal_table()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_real_ganga_segments_loaded():
    assert len(SEGMENTS) > 50
    assert all(s["source"] != "SYNTHETIC_TEST_FIXTURE" for s in SEGMENTS)
    assert all(s["river"] == "Ganga" for s in SEGMENTS)


def test_priority_top15_sorted():
    data = client.get("/priority").json()
    assert len(data) == 15
    hours = [row["time_to_breach_hours"] for row in data]
    assert hours == sorted(hours)
    assert "risk_score" in data[0]
    assert "composite_risk_score" in data[0]


def test_map_layer_is_geojson():
    data = client.get("/layers/segments").json()
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == len(SEGMENTS)
    lon, lat = data["features"][0]["geometry"]["coordinates"]
    assert 87.5 <= lon <= 88.2
    assert 24.8 <= lat <= 25.3


def test_model_scores():
    scores = client.get("/model/scores").json()
    assert len(scores) == len(SEGMENTS)
    assert all(0 <= v <= 1 for v in scores.values())


def test_verification_rejects_unknown_segment():
    body = {"segment_id": "FAKE", "engineer_name": "T", "result": "confirmed",
            "lat": 25.0, "lon": 87.9}
    assert client.post("/verification", json=body).status_code == 404


def test_recalibration_needs_enough_samples():
    result = client.post("/recalibration/run").json()
    assert result["changed"] is False


def test_recalibration_raises_threshold_on_false_positives():
    sample_ids = [s["segment_id"] for s in SEGMENTS[:3]]
    for seg in sample_ids:
        body = {"segment_id": seg, "engineer_name": "T", "result": "false_positive",
                "lat": 25.0, "lon": 87.9}
        assert client.post("/verification", json=body).status_code == 200
    result = client.post("/recalibration/run").json()
    assert result["changed"] is True
    assert result["new"]["high_risk"] == 0.75
    assert client.get("/recalibration/thresholds").json()["high_risk"] == 0.75


@pytest.mark.parametrize("lang", ["en", "bn", "hi"])
def test_pdf_brief(lang):
    r = client.get(f"/reports/brief?lang={lang}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
