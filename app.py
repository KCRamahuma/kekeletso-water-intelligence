"""Karoo Basin Water Intelligence portfolio prototype.

This app uses synthetic demonstration data. It is not a live industrial system
and does not represent measured field data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from generate_demo_data import OUT, main as generate_demo_data

st.set_page_config(page_title="Water Intelligence Portfolio Prototype", page_icon="💧", layout="wide")

REQUIRED = ["Stream", "Timestamp", "Flow_m3_h", "Pressure_kPa", "EC_mS_cm", "pH", "Temperature_C"]


def ensure_demo_data() -> Path:
    if not OUT.exists():
        generate_demo_data()
    return OUT


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    missing = [column for column in REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df["Salinity_mg_L"] = df["EC_mS_cm"] * 640
    df["Quality_Flag"] = np.select(
        [df["pH"].between(6.0, 8.5) & (df["EC_mS_cm"] < 2.25),
         df["pH"].between(6.0, 8.5)],
        ["Within screening range", "Review salinity"],
        default="Review pH and salinity",
    )
    return df


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    features = ["Flow_m3_h", "Pressure_kPa", "EC_mS_cm", "pH"]
    result = df.copy()
    scaled = StandardScaler().fit_transform(result[features])
    model = IsolationForest(contamination=0.03, random_state=42)
    result["Anomaly"] = model.fit_predict(scaled) == -1
    result["Anomaly_Score"] = model.decision_function(scaled)
    return result


def digital_twin_projection(df: pd.DataFrame, throughput_change: float, pressure_change: float, temperature_change: float) -> pd.DataFrame:
    baseline = df.groupby("Timestamp", as_index=False).agg(
        flow_m3_h=("Flow_m3_h", "mean"),
        pressure_kpa=("Pressure_kPa", "mean"),
        temperature_c=("Temperature_C", "mean"),
    ).tail(168)
    projected = baseline.copy()
    projected["projected_flow_m3_h"] = projected["flow_m3_h"] * (1 + throughput_change / 100)
    projected["projected_pressure_kpa"] = projected["pressure_kpa"] + pressure_change
    projected["projected_temperature_c"] = projected["temperature_c"] + temperature_change
    projected["pressure_status"] = np.where(
        projected["projected_pressure_kpa"].between(380, 470), "Within illustrative range", "Review condition"
    )
    return projected


st.title("Karoo Basin Water Intelligence")
st.caption("Portfolio prototype • Python • pandas • scikit-learn • Streamlit • synthetic demonstration data")
st.warning("This is an academic/portfolio prototype using synthetic data. It is not a live industrial digital twin, a validated environmental model or measured Karoo Basin field data.")

with st.sidebar:
    st.header("Data")
    demo_path = ensure_demo_data()
    uploaded = st.file_uploader("Optional CSV upload", type="csv")
    st.caption("Expected columns: " + ", ".join(REQUIRED))

try:
    data = load_data(uploaded if uploaded is not None else str(demo_path)) if uploaded is None else load_data(uploaded)
except Exception as exc:
    st.error(f"Could not load the data: {exc}")
    st.stop()

analyzed = detect_anomalies(data)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Records", f"{len(analyzed):,}")
k2.metric("Streams", analyzed["Stream"].nunique())
k3.metric("Flagged readings", f"{analyzed['Anomaly'].sum():,}")
k4.metric("Average flow", f"{analyzed['Flow_m3_h'].mean():.1f} m³/h")

tab_overview, tab_quality, tab_anomaly, tab_twin = st.tabs(["Overview", "Water quality", "Anomaly detection", "Digital twin-inspired prototype"])

with tab_overview:
    st.subheader("Operating trends")
    summary = analyzed.groupby("Timestamp", as_index=False).agg(
        Flow_m3_h=("Flow_m3_h", "mean"),
        Pressure_kPa=("Pressure_kPa", "mean"),
        Temperature_C=("Temperature_C", "mean"),
    )
    st.plotly_chart(px.line(summary, x="Timestamp", y=["Flow_m3_h", "Pressure_kPa"], title="Average flow and pressure"), use_container_width=True)
    st.download_button("Download demonstration data", data=data.to_csv(index=False), file_name="synthetic_water_data.csv", mime="text/csv")

with tab_quality:
    st.subheader("Water-quality screening")
    q1, q2 = st.columns(2)
    with q1:
        st.plotly_chart(px.scatter(analyzed, x="EC_mS_cm", y="pH", color="Quality_Flag", hover_data=["Stream", "Timestamp"], title="pH and electrical conductivity screening"), use_container_width=True)
    with q2:
        quality_counts = analyzed["Quality_Flag"].value_counts().rename_axis("Quality_Flag").reset_index(name="Readings")
        st.plotly_chart(px.bar(quality_counts, x="Quality_Flag", y="Readings", title="Screening flags"), use_container_width=True)
    st.dataframe(analyzed[["Timestamp", "Stream", "EC_mS_cm", "pH", "Salinity_mg_L", "Quality_Flag"]].tail(20), use_container_width=True)

with tab_anomaly:
    st.subheader("Anomaly detection")
    st.write("Isolation Forest is used here as an exploratory screening method. A flagged reading requires engineering investigation; it is not proof of a leak or equipment failure.")
    anomaly_view = analyzed[analyzed["Anomaly"]]
    st.plotly_chart(px.scatter(analyzed, x="Timestamp", y="Flow_m3_h", color="Anomaly", hover_data=["Stream", "Pressure_kPa", "EC_mS_cm"], title="Flow readings and flagged observations"), use_container_width=True)
    st.dataframe(anomaly_view[["Timestamp", "Stream", "Flow_m3_h", "Pressure_kPa", "EC_mS_cm", "Anomaly_Score"]].sort_values("Anomaly_Score"), use_container_width=True)

with tab_twin:
    st.subheader("Digital twin-inspired process view")
    st.write("This prototype creates a simplified virtual view of process behaviour from historical demonstration data. The controls explore illustrative scenarios; they do not control real equipment or predict a validated plant response.")
    c1, c2, c3 = st.columns(3)
    throughput = c1.slider("Throughput change (%)", -20, 20, 0)
    pressure = c2.slider("Pressure offset (kPa)", -60, 60, 0)
    temperature = c3.slider("Temperature offset (°C)", -5, 5, 0)
    projection = digital_twin_projection(analyzed, throughput, pressure, temperature)
    st.plotly_chart(px.line(projection, x="Timestamp", y=["flow_m3_h", "projected_flow_m3_h"], title="Baseline versus illustrative projected flow"), use_container_width=True)
    st.plotly_chart(px.line(projection, x="Timestamp", y=["pressure_kpa", "projected_pressure_kpa"], title="Baseline versus illustrative projected pressure"), use_container_width=True)
    status_counts = projection["pressure_status"].value_counts().rename_axis("Status").reset_index(name="Hours")
    st.plotly_chart(px.bar(status_counts, x="Status", y="Hours", title="Illustrative pressure-screening status"), use_container_width=True)

st.divider()
st.caption("Portfolio note: the project demonstrates reproducible data preparation, visualisation, anomaly screening and scenario modelling using synthetic data.")
