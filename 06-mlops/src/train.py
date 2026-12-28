"""Train and package the California Housing RidgeCV pipeline."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import add_housing_features

DEFAULT_MODEL_PATH = Path("generated-models/03_california_housing_regression.joblib")


def train_california_housing_pipeline(
    output_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[Pipeline, dict[str, float]]:
    """Train a leakage-safe RidgeCV pipeline and save it with joblib."""
    data = fetch_california_housing(as_frame=True)
    X = add_housing_features(data.data)
    y = data.target.rename("MedHouseVal")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RidgeCV(alphas=np.logspace(-2, 2, 30))),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return pipeline, metrics


if __name__ == "__main__":
    _, metrics = train_california_housing_pipeline()
    print(
        f"Saved model to {DEFAULT_MODEL_PATH} | "
        f"MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, R2={metrics['r2']:.4f}"
    )
