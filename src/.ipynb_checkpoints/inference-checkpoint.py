import numpy as np
import pandas as pd
import joblib
from pathlib import Path


def load_artifacts(project_root="."):
    root = Path(project_root)

    model = joblib.load(
        root / "models/final_rul_model_E3.joblib"
    )
    features = joblib.load(
        root / "models/final_rul_features_E3.joblib"
    )
    hi_artifact = joblib.load(
        root / "models/pca_health_index.joblib"
    )

    return model, features, hi_artifact

def build_engine_features(raw_data, hi_artifact, features):
    """
    Convert raw engine sensor history into E3 model features.
    Uses training-fitted PCA and causal feature engineering.
    """

    df = raw_data.copy()

    # Validate required columns
    required = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + hi_artifact["useful_sensors"]
    )

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # Health Index using training-fitted transformations
    sensors = hi_artifact["useful_sensors"]

    scaled = hi_artifact["scaler"].transform(df[sensors])

    pc1 = hi_artifact["pca"].transform(scaled)[:, 0]

    hi_raw = pc1 * hi_artifact["direction"]

    df["HI_PCA"] = np.clip(
        (hi_raw - hi_artifact["hi_lower"])
        / (hi_artifact["hi_upper"] - hi_artifact["hi_lower"]),
        0,
        1
    )

    # Causal smoothing
    window = hi_artifact["smoothing_window"]

    df["HI_PCA_smoothed"] = (
        df.groupby("engine_id")["HI_PCA"]
        .transform(
            lambda x: x.rolling(
                window=window,
                min_periods=1
            ).mean()
        )
    )

    # HI rates
    grouped_hi = df.groupby("engine_id")["HI_PCA_smoothed"]

    df["HI_rate"] = grouped_hi.diff().fillna(0)

    for window in [10, 20, 30]:
        df[f"HI_rate_{window}"] = (
            df.groupby("engine_id")["HI_rate"]
            .transform(
                lambda x: x.rolling(
                    window=window,
                    min_periods=window if window > 10 else 1
                ).mean()
            )
        )

    # Sensor history
    for sensor in sensors:
        grouped = df.groupby("engine_id")[sensor]

        df[f"{sensor}_lag_1"] = grouped.shift(1)
        df[f"{sensor}_lag_3"] = grouped.shift(3)
        df[f"{sensor}_diff_1"] = grouped.diff(1)

    # Match training-time handling of first differences
    diff_cols = [
        c for c in features if c.endswith("_diff_1")
    ]

    df[diff_cols] = df[diff_cols].fillna(0)

    # Verify feature availability and order
    missing_features = [
        c for c in features if c not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    return df, df[features].copy()
# Add your verified build_engine_features() function here.

def predict_latest_rul(raw_data, model, features, hi_artifact):

    processed, X = build_engine_features(
        raw_data,
        hi_artifact,
        features
    )

    # Select latest observation for each engine
    latest = (
        processed
        .sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    X_latest = latest[features]

    predictions = np.clip(
        model.predict(X_latest),
        0,
        125
    )

    results = latest[
        ["engine_id", "cycle", "HI_PCA_smoothed"]
    ].copy()

    results["predicted_RUL"] = predictions

    return results

def classify_health(hi, rul):

    if rul <= 25 or hi <= 0.20:
        return "Critical"

    elif rul <= 50 or hi <= 0.40:
        return "High Priority"

    elif rul <= 75 or hi <= 0.65:
        return "Monitor"

    else:
        return "Normal"

def add_maintenance_status(results):

    results = results.copy()

    results["health_status"] = results.apply(
        lambda row: classify_health(
            row["HI_PCA_smoothed"],
            row["predicted_RUL"]
        ),
        axis=1
    )

    priority_order = {
        "Critical": 1,
        "High Priority": 2,
        "Monitor": 3,
        "Normal": 4
    }

    results["priority"] = (
        results["health_status"]
        .map(priority_order)
    )

    return results.sort_values(
        ["priority", "predicted_RUL"]
    ).reset_index(drop=True)

def add_uncertainty_estimate(results, margin=10):

    results = results.copy()

    results["RUL_lower"] = np.clip(
        results["predicted_RUL"] - margin,
        0,
        125
    )

    results["RUL_upper"] = np.clip(
        results["predicted_RUL"] + margin,
        0,
        125
    )

    results["uncertainty_margin"] = margin

    results["uncertainty_type"] = "Provisional, not calibrated"

    return results


USEFUL_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_6",
    "sensor_7", "sensor_8", "sensor_9", "sensor_11",
    "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]


def calculate_engine_diagnostics(
    processed_df,
    engine_id,
    prediction_row,
    window=30
):
    """
    Summarise observed degradation for one engine.

    processed_df must contain:
    engine_id, cycle, HI_PCA_smoothed and useful sensor columns.

    prediction_row must be the corresponding row from
    predict_latest_rul().
    """

    engine = (
        processed_df[processed_df["engine_id"] == engine_id]
        .sort_values("cycle")
        .copy()
    )

    if engine.empty:
        raise ValueError(f"No history found for engine {engine_id}.")

    if "HI_PCA_smoothed" not in engine.columns:
        raise ValueError("HI_PCA_smoothed is missing from processed data.")

    hi = engine["HI_PCA_smoothed"].dropna()

    if hi.empty:
        raise ValueError("No valid Health Index observations found.")

    latest = engine.iloc[-1]
    first_hi = float(hi.iloc[0])
    latest_hi = float(hi.iloc[-1])

    recent = hi.tail(min(window, len(hi)))
    previous = hi.iloc[-2 * window:-window]

    recent_slope = (
        float(np.polyfit(np.arange(len(recent)), recent, 1)[0])
        if len(recent) >= 2 else np.nan
    )

    previous_slope = (
        float(np.polyfit(np.arange(len(previous)), previous, 1)[0])
        if len(previous) >= 2 else np.nan
    )

    acceleration = (
        recent_slope - previous_slope
        if np.isfinite(previous_slope) and np.isfinite(recent_slope)
        else np.nan
    )

    # Descriptive sensor trends over the latest observed window.
    sensor_rows = []

    for sensor in USEFUL_SENSORS:
        if sensor not in engine.columns:
            continue

        values = engine[sensor].dropna()

        if len(values) < 5:
            continue

        recent_values = values.tail(min(window, len(values)))

        sensor_std = float(values.std())

        if not np.isfinite(sensor_std) or sensor_std == 0:
            continue

        slope = float(
            np.polyfit(
                np.arange(len(recent_values)),
                recent_values,
                1
            )[0]
        )

        sensor_rows.append({
            "sensor": sensor,
            "latest_value": float(values.iloc[-1]),
            "recent_slope": slope,
            "standardised_slope": slope / sensor_std
        })

    sensor_trends = pd.DataFrame(sensor_rows)

    if not sensor_trends.empty:
        sensor_trends["trend_strength"] = (
            sensor_trends["standardised_slope"].abs()
        )
        sensor_trends = sensor_trends.sort_values(
            "trend_strength",
            ascending=False
        )

    prediction = prediction_row.iloc[0]

    diagnostics = {
        "engine_id": engine_id,
        "first_cycle": int(engine["cycle"].min()),
        "latest_cycle": int(latest["cycle"]),
        "observations": int(len(engine)),
        "initial_health_index": first_hi,
        "latest_health_index": latest_hi,
        "health_index_change": latest_hi - first_hi,
        "recent_hi_slope": recent_slope,
        "previous_hi_slope": previous_slope,
        "degradation_acceleration": acceleration,
        "predicted_RUL": float(prediction["predicted_RUL"]),
        "health_status": prediction["health_status"]
    }

    return diagnostics, sensor_trends
