import pandas as pd


def add_health_index(df, pca_artifact):

    df = df.copy()

    scaler = pca_artifact["scaler"]
    pca = pca_artifact["pca"]

    sensors = pca_artifact["useful_sensors"]

    direction = pca_artifact["direction"]
    lower = pca_artifact["hi_lower"]
    upper = pca_artifact["hi_upper"]

    window = pca_artifact["smoothing_window"]

    # Standardize sensor readings
    X_scaled = scaler.transform(df[sensors])

    # PCA transformation
    pc1 = pca.transform(X_scaled)[:, 0]

    # Direction correction
    hi_raw = direction * pc1

    # Fixed scaling using training bounds
    hi_scaled = (hi_raw - lower) / (upper - lower)

    hi_scaled = hi_scaled.clip(0, 1)

    df["HI_PCA_raw"] = hi_scaled

    # Causal smoothing within each engine
    df["HI_PCA_smoothed"] = (
        df.groupby("engine_id")["HI_PCA_raw"]
        .transform(
            lambda s: s.rolling(
                window=window,
                min_periods=1
            ).mean()
        )
    )

    # Instantaneous HI degradation rate
    df["HI_rate"] = (
        df.groupby("engine_id")["HI_PCA_smoothed"]
        .diff()
        .fillna(0)
    )

    # Rolling mean of the latest 10 HI rates
    df["HI_rate_10"] = (
        df.groupby("engine_id")["HI_rate"]
        .transform(
            lambda s: s.rolling(
                window=10,
                min_periods=1
            ).mean()
        )
    )

    return df