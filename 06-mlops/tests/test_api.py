"""Tests for feature engineering, training, and FastAPI inference endpoints."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.utils import Bunch

import src.train as train_module
from src.app import app
from src.features import MODEL_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, add_housing_features
from src.train import train_california_housing_pipeline

SAMPLE_PAYLOAD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def _mock_california_housing(as_frame: bool = True) -> Bunch:
    """Return a deterministic offline housing dataset for fast unit tests."""
    rng = np.random.default_rng(42)
    n_rows = 200
    df = pd.DataFrame(
        {
            "MedInc": rng.uniform(1.5, 10.0, n_rows),
            "HouseAge": rng.uniform(5.0, 50.0, n_rows),
            "AveRooms": rng.uniform(3.0, 8.0, n_rows),
            "AveBedrms": rng.uniform(0.8, 1.5, n_rows),
            "Population": rng.uniform(100.0, 3000.0, n_rows),
            "AveOccup": rng.uniform(1.5, 4.5, n_rows),
            "Latitude": rng.uniform(33.0, 39.0, n_rows),
            "Longitude": rng.uniform(-122.5, -117.0, n_rows),
        },
        columns=RAW_FEATURE_COLUMNS,
    )
    target = pd.Series(0.45 * df["MedInc"] + 0.01 * df["HouseAge"] + rng.normal(0, 0.1, n_rows))
    return Bunch(data=df, target=target)


def test_add_housing_features_computes_expected_ratios():
    df = pd.DataFrame([SAMPLE_PAYLOAD])
    result = add_housing_features(df)
    assert list(result.columns) == MODEL_FEATURE_COLUMNS
    assert result["bedrooms_per_room"].iloc[0] == pytest.approx(1.0238 / 6.9841)
    assert result["rooms_per_person"].iloc[0] == pytest.approx(6.9841 / 2.5556)


def test_add_housing_features_rejects_non_positive_denominators():
    bad = pd.DataFrame([{**SAMPLE_PAYLOAD, "AveRooms": 0.0}])
    with pytest.raises(ValueError, match="strictly positive"):
        add_housing_features(bad)


def test_train_pipeline_saves_model_and_achieves_reasonable_r2(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "fetch_california_housing", _mock_california_housing)
    model_path = tmp_path / "test_housing.joblib"
    pipeline, metrics = train_california_housing_pipeline(output_path=model_path)
    assert model_path.exists()
    assert metrics["r2"] > 0.85
    assert pipeline is not None


def test_api_health_and_predict(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "fetch_california_housing", _mock_california_housing)
    model_path = tmp_path / "api_housing.joblib"
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True

        pred_resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["predicted_value_100k"] > 0
        assert pred_data["predicted_price_usd"] == pytest.approx(
            pred_data["predicted_value_100k"] * 100_000, rel=1e-3
        )


def test_api_rejects_invalid_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "fetch_california_housing", _mock_california_housing)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "api_housing.joblib"))

    with TestClient(app) as client:
        bad_payload = {**SAMPLE_PAYLOAD, "AveRooms": -1.0}
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422
