import joblib
import pandas as pd
from pathlib import Path

from src.features.inference_features import create_sensor_features
from src.features.health_index import add_health_index


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODEL_DIR / "rul_model_D.joblib")
pca_artifact = joblib.load(MODEL_DIR / "pca_health_index.joblib")
features = joblib.load(MODEL_DIR / "features_D.joblib")


def predict_rul(engine_history):

    df = engine_history.copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    df = create_sensor_features(
        df,
        pca_artifact["useful_sensors"]
    )

    df = add_health_index(
        df,
        pca_artifact
    )

    # Use only the latest observation for each engine
    latest = (
        df.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .copy()
    )

    X = latest[features]

    predictions = model.predict(X)

    latest["Predicted_RUL"] = predictions.clip(0, 125)

    return latest[
        ["engine_id", "cycle", "HI_PCA_smoothed",
         "HI_rate", "HI_rate_10", "Predicted_RUL"]
    ].reset_index(drop=True)