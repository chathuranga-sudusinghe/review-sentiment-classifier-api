from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app, predictor

client = TestClient(app)


def test_predict_positive_response_includes_probability(monkeypatch) -> None:
    monkeypatch.setattr(
        predictor,
        "predict",
        lambda text: {
            "sentiment": "positive",
            "confidence": 0.91,
            "probability": 0.91,
        },
    )

    response = client.post("/predict", json={"text": "A very good review."})

    assert response.status_code == 200
    assert response.json() == {
        "sentiment": "positive",
        "confidence": 0.91,
        "probability": 0.91,
    }


def test_predict_negative_response_has_valid_scores(monkeypatch) -> None:
    monkeypatch.setattr(
        predictor,
        "predict",
        lambda text: {
            "sentiment": "negative",
            "confidence": 0.8,
            "probability": 0.2,
        },
    )

    response = client.post("/predict", json={"text": "A very poor review."})

    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "negative"
    assert 0.0 <= data["confidence"] <= 1.0
    assert 0.0 <= data["probability"] <= 1.0


def test_predict_empty_text() -> None:
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422


def test_predict_empty_after_cleaning() -> None:
    response = client.post("/predict", json={"text": "<br /> !!!"})

    assert response.status_code == 422
    assert response.json()["detail"] == "Review text contains no usable content."


def test_predict_internal_error_does_not_expose_details(monkeypatch) -> None:
    def fail_prediction(text: str):
        raise RuntimeError("sensitive implementation detail")

    monkeypatch.setattr(predictor, "predict", fail_prediction)

    response = client.post("/predict", json={"text": "Valid review text"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction service failed."
    assert "sensitive" not in response.text


def test_predict_missing_text_field() -> None:
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_invalid_body_type() -> None:
    response = client.post("/predict", json={"text": 12345})

    assert response.status_code == 422
