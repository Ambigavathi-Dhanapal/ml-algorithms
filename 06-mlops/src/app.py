"""FastAPI serving application for the California Housing regression pipeline."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from src.features import add_housing_features
from src.train import DEFAULT_MODEL_PATH, train_california_housing_pipeline


class HousingFeatures(BaseModel):
    """Input schema matching California Housing district features."""

    MedInc: float = Field(..., gt=0, description="Median income in block group ($10k)")
    HouseAge: float = Field(..., ge=1, description="Median house age in block group")
    AveRooms: float = Field(..., gt=0, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, description="Block group population")
    AveOccup: float = Field(..., gt=0, description="Average household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Block group latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Block group longitude")


class PredictionResponse(BaseModel):
    """Predicted median house value in $100k units and USD."""

    predicted_value_100k: float
    predicted_price_usd: float


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    model_loaded: bool
    model_path: str


def _resolve_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def _load_or_train_pipeline(model_path: Path) -> Pipeline:
    if model_path.exists():
        return joblib.load(model_path)
    pipeline, _ = train_california_housing_pipeline(output_path=model_path)
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the saved joblib pipeline on startup (or train if missing)."""
    model_path = _resolve_model_path()
    app.state.model_path = str(model_path)
    app.state.pipeline = _load_or_train_pipeline(model_path)
    yield


app = FastAPI(
    title="California Housing Price Predictor",
    description="Leakage-safe Scikit-learn RidgeCV pipeline served via FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service and model readiness."""
    pipeline = getattr(app.state, "pipeline", None)
    return HealthResponse(
        status="ok",
        model_loaded=pipeline is not None,
        model_path=getattr(app.state, "model_path", str(_resolve_model_path())),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: HousingFeatures) -> PredictionResponse:
    """Predict median house value for a California district."""
    pipeline: Pipeline | None = getattr(app.state, "pipeline", None)
    if pipeline is None:
        model_path = _resolve_model_path()
        pipeline = _load_or_train_pipeline(model_path)
        app.state.pipeline = pipeline
        app.state.model_path = str(model_path)

    features_df = add_housing_features(pd.DataFrame([payload.model_dump()]))
    pred_100k = float(pipeline.predict(features_df)[0])
    return PredictionResponse(
        predicted_value_100k=round(pred_100k, 4),
        predicted_price_usd=round(pred_100k * 100_000, 2),
    )
