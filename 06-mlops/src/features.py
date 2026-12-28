"""Feature engineering utilities shared between training and serving."""

import pandas as pd

RAW_FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

MODEL_FEATURE_COLUMNS = [
    *RAW_FEATURE_COLUMNS,
    "bedrooms_per_room",
    "rooms_per_person",
]


def add_housing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain ratio features for the California Housing pipeline."""
    enriched = df.copy()
    if (enriched["AveRooms"] <= 0).any() or (enriched["AveOccup"] <= 0).any():
        raise ValueError("AveRooms and AveOccup must be strictly positive.")
    enriched["bedrooms_per_room"] = enriched["AveBedrms"] / enriched["AveRooms"]
    enriched["rooms_per_person"] = enriched["AveRooms"] / enriched["AveOccup"]
    return enriched[MODEL_FEATURE_COLUMNS]
