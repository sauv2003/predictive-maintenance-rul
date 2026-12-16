import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import traceback

from src.inference import (
    load_artifacts,
    build_engine_features,
    predict_latest_rul,
    add_maintenance_status,
    add_uncertainty_estimate,
    calculate_engine_diagnostics,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

st.title("Predictive Maintenance Command Center")
st.caption("NASA C-MAPSS FD001 | Frozen XGBoost Model E3")


REQUIRED_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [
        "sensor_2", "sensor_3", "sensor_4", "sensor_6",
        "sensor_7", "sensor_8", "sensor_9", "sensor_11",
        "sensor_12", "sensor_13", "sensor_14", "sensor_15",
        "sensor_17", "sensor_20", "sensor_21",
    ]
)


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

def validate_input_data(df: pd.DataFrame):

    df = df.copy()
    errors = []
    warnings = []

    # Empty data
    if df.empty:
        return df, ["The uploaded file contains no records."], warnings

    # Required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing required columns: {missing_columns}"
        )
        return df, errors, warnings

    # Convert required columns to numeric
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Missing or invalid values
    invalid_counts = df[REQUIRED_COLUMNS].isna().sum()
    invalid_counts = invalid_counts[invalid_counts > 0]

    if not invalid_counts.empty:
        errors.append(
            "Missing or non-numeric values detected: "
            + str(invalid_counts.to_dict())
        )

    # Infinite values
    if not np.isfinite(
        df[REQUIRED_COLUMNS].to_numpy()
    ).all():
        errors.append(
            "Infinite values detected in numeric columns."
        )

    if errors:
        return df, errors, warnings

    # Engine IDs and cycles must be positive
    if (df["engine_id"] <= 0).any():
        errors.append("Engine IDs must be positive.")

    if (df["cycle"] <= 0).any():
        errors.append("Cycle numbers must be positive.")

    if errors:
        return df, errors, warnings

    # Duplicate engine-cycle combinations
    duplicate_count = df.duplicated(
        subset=["engine_id", "cycle"]
    ).sum()

    if duplicate_count:
        errors.append(
            f"Found {duplicate_count} duplicate engine-cycle records."
        )

    # Short engine histories
    cycle_counts = (
        df.groupby("engine_id")["cycle"].nunique()
    )

    short_history = cycle_counts[cycle_counts < 31]

    if not short_history.empty:
        warnings.append(
            f"{len(short_history)} engine(s) have fewer than "
            "31 observations. Some rolling degradation features "
            "may rely on model imputation."
        )

    # Check input ordering
    for engine_id, group in df.groupby(
        "engine_id", sort=False
    ):
        if not group["cycle"].is_monotonic_increasing:
            warnings.append(
                f"Engine {engine_id} records are not sorted by cycle. "
                "The inference pipeline will sort them."
            )

    return df, errors, warnings


# ============================================================
# 3. LOAD MODEL ARTIFACTS
# ============================================================

@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    model, features, hi_artifact = get_artifacts()

except Exception as e:
    st.error(f"Could not load model artifacts: {e}")
    st.stop()


# ============================================================
# 4. SIDEBAR AND FILE UPLOAD
# ============================================================

st.sidebar.header("Data Input")

uploaded_file = st.sidebar.file_uploader(
    "Upload engine sensor CSV",
    type=["csv"],
)

st.sidebar.caption(
    "Required: engine_id, cycle, setting_1 to setting_3, "
    "and sensors 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, "
    "15, 17, 20 and 21."
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("**Model:** XGBoost E3")
st.sidebar.write("**Dataset:** NASA C-MAPSS FD001")
st.sidebar.write("**Features:** 69")
st.sidebar.write("**Health Index:** PCA-based")


if uploaded_file is None:

    st.info(
        "Upload an engine sensor CSV file in the sidebar "
        "to run predictions."
    )

    st.markdown(
        """
        ### Application workflow

        1. Upload engine sensor history.
        2. Validate the input data.
        3. Generate Health Index and degradation features.
        4. Predict Remaining Useful Life.
        5. Review engine health and maintenance priorities.
        6. Investigate individual engine degradation.
        """
    )

    st.stop()


# ============================================================
# 5. READ AND VALIDATE INPUT
# ============================================================

try:
    df = pd.read_csv(uploaded_file)

except Exception as e:
    st.error(f"Failed to read CSV file: {e}")
    st.stop()


df, errors, warnings = validate_input_data(df)


if errors:

    st.error("Input validation failed.")

    for error in errors:
        st.write(f"- {error}")

    st.stop()


for warning in warnings:
    st.warning(warning)


st.success(
    f"Input validation successful. "
    f"{len(df):,} records across "
    f"{df['engine_id'].nunique():,} engines."
)


# ============================================================
# 6. FEATURE ENGINEERING AND MODEL INFERENCE
# ============================================================
logger.info("Starting prediction pipeline")

try:

    processed_df, feature_matrix = build_engine_features(
        df,
        hi_artifact,
        features,
    )
    logger.info("Feature engineering completed")

    results = predict_latest_rul(
        df,
        model,
        features,
        hi_artifact,
    )
    
    logger.info("Predictions generated successfully")

    results = add_maintenance_status(results)

    # Provisional illustrative margin.
    # This is NOT a calibrated prediction interval.
    results = add_uncertainty_estimate(
        results,
        margin=10,
    )



except Exception as e:
    logger.exception("Prediction pipeline failed")
    st.error(f"Prediction failed: {e}")
    st.code(traceback.format_exc())
    st.stop()


if results.empty:
    st.error("No engine predictions were generated.")
    st.stop()


# ============================================================
# 7. OUTPUT VALIDATION
# ============================================================

expected_output_columns = [
    "engine_id",
    "cycle",
    "HI_PCA_smoothed",
    "predicted_RUL",
    "health_status",
    "priority",
    "RUL_lower",
    "RUL_upper",
]

missing_output_columns = [
    col for col in expected_output_columns
    if col not in results.columns
]

if missing_output_columns:

    st.error(
        f"Missing prediction output columns: "
        f"{missing_output_columns}"
    )

    st.stop()


# ============================================================
# 8. OVERVIEW KPIs
# ============================================================

st.divider()

st.header("Fleet Overview")

total_engines = len(results)

counts = results["health_status"].value_counts()

critical = int(counts.get("Critical", 0))
high = int(counts.get("High Priority", 0))
monitor = int(counts.get("Monitor", 0))
normal = int(counts.get("Normal", 0))

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Engines",
    total_engines,
)

c2.metric(
    "Critical",
    critical,
)

c3.metric(
    "High Priority",
    high,
)

c4.metric(
    "Average Predicted RUL",
    f"{results['predicted_RUL'].mean():.2f} cycles",
)


# ============================================================
# 9. HEALTH DISTRIBUTION AND RUL DISTRIBUTION
# ============================================================

st.divider()

left, right = st.columns(2)


with left:

    st.subheader("Engine Health Distribution")

    health_chart = pd.DataFrame({
        "Status": [
            "Critical",
            "High Priority",
            "Monitor",
            "Normal",
        ],
        "Engines": [
            critical,
            high,
            monitor,
            normal,
        ],
    })

    fig_health = px.pie(
        health_chart,
        names="Status",
        values="Engines",
        hole=0.55,
    )

    st.plotly_chart(
        fig_health,
        use_container_width=True,
    )


with right:

    st.subheader("Predicted RUL Distribution")

    fig_rul = px.histogram(
        results,
        x="predicted_RUL",
        nbins=20,
        title="Remaining Useful Life Distribution",
        labels={
            "predicted_RUL": "Predicted RUL (cycles)"
        },
    )

    st.plotly_chart(
        fig_rul,
        use_container_width=True,
    )


# ============================================================
# 10. ENGINE MONITORING TABLE
# ============================================================

st.divider()

st.header("Engine Monitoring")

status_filter = st.multiselect(
    "Filter by health status",
    options=[
        "Critical",
        "High Priority",
        "Monitor",
        "Normal",
    ],
    default=[
        "Critical",
        "High Priority",
        "Monitor",
        "Normal",
    ],
)

filtered = results[
    results["health_status"].isin(status_filter)
].copy()

filtered = filtered.sort_values(
    ["priority", "predicted_RUL"],
    ascending=[True, True],
)

display_cols = [
    "engine_id",
    "cycle",
    "HI_PCA_smoothed",
    "predicted_RUL",
    "RUL_lower",
    "RUL_upper",
    "health_status",
    "priority",
]

st.dataframe(
    filtered[display_cols].round(3),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "The RUL lower and upper bounds use an illustrative "
    "±10-cycle margin. They are not calibrated statistical "
    "prediction intervals."
)


# ============================================================
# 11. INDIVIDUAL ENGINE SELECTION
# ============================================================

st.divider()

st.header("Individual Engine Diagnostics")

engine_ids = sorted(
    results["engine_id"].unique().tolist()
)

selected_engine = st.selectbox(
    "Select engine for detailed analysis",
    engine_ids,
    key="selected_engine",
)

selected_prediction = results[
    results["engine_id"] == selected_engine
]

engine = selected_prediction.iloc[0]


# ============================================================
# 12. ENGINE HEALTH SUMMARY
# ============================================================

a, b, c, d = st.columns(4)

a.metric(
    "Latest Cycle",
    int(engine["cycle"]),
)

b.metric(
    "Health Index",
    f"{float(engine['HI_PCA_smoothed']):.3f}",
)

c.metric(
    "Predicted RUL",
    f"{float(engine['predicted_RUL']):.2f} cycles",
)

d.metric(
    "Maintenance Status",
    str(engine["health_status"]),
)


# ============================================================
# 13. ENGINE DIAGNOSTICS
# ============================================================

try:

    diagnostics, sensor_trends = calculate_engine_diagnostics(
        processed_df,
        selected_engine,
        selected_prediction,
    )

except Exception as e:

    st.error(
        f"Could not calculate engine diagnostics: {e}"
    )

    st.stop()


# ============================================================
# 14. HEALTH INDEX DEGRADATION HISTORY
# ============================================================

st.subheader("Health Index Degradation")

engine_history = processed_df[
    processed_df["engine_id"] == selected_engine
].sort_values("cycle")

fig_hi = px.line(
    engine_history,
    x="cycle",
    y="HI_PCA_smoothed",
    markers=True,
    title=f"Engine {selected_engine} — Health Index History",
    labels={
        "cycle": "Operating Cycle",
        "HI_PCA_smoothed": "Health Index",
    },
)

fig_hi.update_yaxes(
    range=[0, 1],
)

st.plotly_chart(
    fig_hi,
    use_container_width=True,
)

st.caption(
    "The Health Index is a PCA-based sensor condition indicator. "
    "A declining trend indicates deterioration in the learned "
    "sensor-health representation."
)


# ============================================================
# 15. DEGRADATION ANALYSIS
# ============================================================

st.subheader("Degradation Analysis")

d1, d2, d3 = st.columns(3)

d1.metric(
    "Initial Health Index",
    f"{diagnostics['initial_health_index']:.3f}",
)

d2.metric(
    "Health Index Change",
    f"{diagnostics['health_index_change']:+.3f}",
)

acceleration = diagnostics["degradation_acceleration"]

d3.metric(
    "Change in HI Slope",
    (
        f"{acceleration:+.5f} per cycle"
        if pd.notna(acceleration)
        else "N/A"
    ),
)

st.caption(
    "A negative Health Index slope indicates declining health. "
    "A negative change in slope indicates that the recent "
    "degradation rate is more negative than the preceding period. "
    "These are descriptive indicators, not failure predictions."
)


# ============================================================
# 16. SENSOR TREND ANALYSIS
# ============================================================

st.subheader("Recent Sensor Trends")

if sensor_trends.empty:

    st.info(
        "Not enough sensor history to calculate sensor trends."
    )

else:

    sensor_display = sensor_trends.head(10).copy()

    fig_sensor = px.bar(
        sensor_display,
        x="standardised_slope",
        y="sensor",
        orientation="h",
        title="Sensors with Strongest Recent Standardised Trends",
        labels={
            "standardised_slope": "Standardised Trend",
            "sensor": "Sensor",
        },
    )

    fig_sensor.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        fig_sensor,
        use_container_width=True,
    )

    st.dataframe(
        sensor_trends[
            [
                "sensor",
                "latest_value",
                "recent_slope",
                "standardised_slope",
            ]
        ].round(4),
        use_container_width=True,
        hide_index=True,
    )


st.caption(
    "Sensor trends are descriptive statistical signals. "
    "They do not establish fault causes or sensor-specific "
    "failure thresholds."
)


# ============================================================
# 17. ENGINE HISTORY SUMMARY
# ============================================================

st.subheader("Engine History Summary")

history_summary = pd.DataFrame({
    "Metric": [
        "Engine ID",
        "First observed cycle",
        "Latest observed cycle",
        "Total observations",
        "Initial Health Index",
        "Latest Health Index",
        "Health Index change",
        "Recent HI slope",
        "Previous HI slope",
        "Degradation acceleration",
    ],
    "Value": [
        diagnostics["engine_id"],
        diagnostics["first_cycle"],
        diagnostics["latest_cycle"],
        diagnostics["observations"],
        round(diagnostics["initial_health_index"], 4),
        round(diagnostics["latest_health_index"], 4),
        round(diagnostics["health_index_change"], 4),
        (
            round(diagnostics["recent_hi_slope"], 6)
            if pd.notna(diagnostics["recent_hi_slope"])
            else "N/A"
        ),
        (
            round(diagnostics["previous_hi_slope"], 6)
            if pd.notna(diagnostics["previous_hi_slope"])
            else "N/A"
        ),
        (
            round(diagnostics["degradation_acceleration"], 6)
            if pd.notna(diagnostics["degradation_acceleration"])
            else "N/A"
        ),
    ],
})

st.dataframe(
    history_summary,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 18. DOWNLOAD PREDICTIONS
# ============================================================

st.divider()

st.header("Export Results")

csv = results.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Predictions CSV",
    data=csv,
    file_name="engine_predictions.csv",
    mime="text/csv",
)

st.caption(
    "Model: Frozen XGBoost E3 | Dataset: NASA C-MAPSS FD001"
)
