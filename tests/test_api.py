"""API contract tests. These run even without a trained model: /health always works,
and /predict returns a well-formed 503 when the artifact is missing — so CI is green
on a fresh checkout, and green-with-predictions once `make train` has run."""
import os

from fastapi.testclient import TestClient

from src.serve import app

client = TestClient(app)

EXAMPLE = {
    "recency": 6, "history": 142.4, "mens": 1, "womens": 0, "newbie": 0,
    "history_segment": "2) $100 - $200", "zip_code": "Surburban", "channel": "Web",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_contract():
    r = client.post("/predict", json=EXAMPLE)
    if os.path.exists(os.environ.get("MODEL_PATH", "models/uplift_model.joblib")):
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"uplift", "recommend_contact", "threshold"}
        assert isinstance(body["uplift"], float)
        assert isinstance(body["recommend_contact"], bool)
    else:
        assert r.status_code == 503        # graceful "model not trained yet"


def test_predict_validation():
    bad = dict(EXAMPLE, recency=-5)        # violates ge=0
    assert client.post("/predict", json=bad).status_code == 422
