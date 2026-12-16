import pandas as pd


def create_sensor_features(df, useful_sensors):
    """
    Create the exact sensor lag and difference features
    used during Model C and Model D training.

    Expects historical data for one or more engines.
    """

    df = df.copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    for sensor in useful_sensors:

        for lag in [1, 3]:

            df[f"{sensor}_lag_{lag}"] = (
                df.groupby("engine_id")[sensor]
                .shift(lag)
            )

        df[f"{sensor}_diff_1"] = (
            df.groupby("engine_id")[sensor]
            .diff(1)
        )

    return df