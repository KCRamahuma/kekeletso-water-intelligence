"""Karoo Basin Water Intelligence portfolio report.

This app uses synthetic demonstration data. It is not a live industrial system,
validated environmental model, or measured field-data product.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

from generate_demo_data import OUT, main as generate_demo_data

st.set_page_config(
    page_title="Karoo Basin Water Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED = [
    "Stream", "Timestamp", "Flow_m3_h", "Pressure_kPa", "EC_mS_cm",
    "pH", "Temperature_C",
]

# A restrained visual system keeps the app readable while giving it a report feel.
st.markdown(
    """
    <style>
    .stApp {background:linear-gradient(135deg,#f7f4ef 0%,#edf7f5 48%,#f4efff 100%);}
    .block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px;}
    h1 {letter-spacing: -0.055em; font-weight: 800; color:#102f46;}
    h2, h3 {letter-spacing: -0.02em;}
    .report-kicker {color:#5b6b7a; text-transform:uppercase; font-size:.76rem;
        font-weight:700; letter-spacing:.12em; margin-bottom:.25rem;}
    .hero {background:linear-gradient(120deg,#102f46 0%,#0c7275 38%,#7657d9 72%,#e06f50 100%);
        color:white; padding:1.8rem 2rem; border-radius:22px; margin-bottom:1rem;
        box-shadow:0 16px 35px rgba(16,47,70,.18);}
    .hero h1 {color:white; font-size:2.7rem; margin:.05rem 0 .4rem;}
    .hero p {color:#f6fffd; max-width:950px; font-size:1.03rem; margin-bottom:0;}
    .hero .eyebrow {color:#ffd4a8; text-transform:uppercase; letter-spacing:.16em;
        font-size:.72rem; font-weight:800; margin-bottom:.55rem;}
    .callout {border-left:4px solid #159a92; background:rgba(237,248,246,.86); padding:.65rem .85rem;
        border-radius:0 10px 10px 0; margin:.4rem 0 1rem 0;}
    .warning {border-left-color:#d9912f; background:#fff7e9;}
    .result {background:rgba(255,255,255,.82); border:1px solid #e3eaf0; border-radius:14px;
        padding:.8rem .9rem; min-height:92px; box-shadow:0 5px 16px rgba(25,52,72,.06);}
    .result strong {display:block; color:#173b4d; margin-bottom:.28rem;}
    .small-note {color:#607080; font-size:.88rem;}
    [data-testid="stMetricValue"] {font-size:1.55rem; color:#123f53;}
    [data-testid="stMetric"] {background:linear-gradient(135deg,#ffffff,#eff8f6);
        border:1px solid #cce6e0; padding:.7rem .85rem; border-radius:14px;
        box-shadow:0 6px 16px rgba(25,52,72,.07);}
    [data-testid="stMetric"]:nth-child(2n) {background:linear-gradient(135deg,#fffaf0,#fff0e7); border-color:#f2d5be;}
    [data-testid="stMetric"]:nth-child(3n) {background:linear-gradient(135deg,#faf8ff,#eee9ff); border-color:#ddd3ff;}
    [data-baseweb="tab-list"] {gap:4px; background:rgba(255,255,255,.62); padding:.35rem; border-radius:13px;}
    button[data-baseweb="tab"] {font-weight:750; border-radius:9px; padding:.55rem .8rem;}
    button[data-baseweb="tab"][aria-selected="true"] {background:#102f46; color:#ffffff;}
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_demo_data() -> Path:
    if not OUT.exists():
        generate_demo_data()
    return OUT


@st.cache_data
def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source, parse_dates=["Timestamp"])
    missing = [column for column in REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = df.copy()
    df["Salinity_mg_L"] = df["EC_mS_cm"] * 640
    if "Season" not in df.columns:
        df["Season"] = "Unlabelled season"
    if "Event_Type" not in df.columns:
        df["Event_Type"] = "Uploaded reading"
    if "Event_Severity" not in df.columns:
        df["Event_Severity"] = "Unlabelled"
    df["Quality_Flag"] = np.select(
        [df["pH"].between(6.0, 8.5) & (df["EC_mS_cm"] < 2.25),
         df["pH"].between(6.0, 8.5)],
        ["Within screening range", "Review salinity"],
        default="Review pH and salinity",
    )
    return df.sort_values("Timestamp").reset_index(drop=True)


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    features = ["Flow_m3_h", "Pressure_kPa", "EC_mS_cm", "pH"]
    result = df.copy()
    scaled = StandardScaler().fit_transform(result[features])
    model = IsolationForest(contamination=0.03, random_state=42)
    result["Anomaly"] = model.fit_predict(scaled) == -1
    result["Anomaly_Score"] = model.decision_function(scaled)
    # A second, intentionally conservative clustering view helps show whether
    # unusual readings form a small group in multivariable space.
    result["Cluster"] = DBSCAN(eps=0.9, min_samples=12).fit_predict(scaled)
    result["Cluster_Outlier"] = result["Cluster"] == -1
    result["Flow_Pressure_Ratio"] = result["Flow_m3_h"] / result["Pressure_kPa"].replace(0, np.nan)
    return result


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Create stable calendar signals for the daily forecast model."""
    day_of_year = index.dayofyear.to_numpy()
    return pd.DataFrame({
        "day_sin": np.sin(2 * np.pi * day_of_year / 365.25),
        "day_cos": np.cos(2 * np.pi * day_of_year / 365.25),
        "dow_sin": np.sin(2 * np.pi * index.dayofweek.to_numpy() / 7),
        "dow_cos": np.cos(2 * np.pi * index.dayofweek.to_numpy() / 7),
    }, index=index)


def forecast_next_12_months(
    df: pd.DataFrame, stream: str, metric: str, horizon_days: int = 365
) -> tuple[pd.DataFrame, dict]:
    """Fit a recursive daily Random Forest forecast with a simple uncertainty band.

    The model is deliberately transparent: recent lags and calendar signals are
    used to predict the selected metric. The interval is based on held-out
    validation error, so it communicates uncertainty rather than pretending to
    be a calibrated prediction interval.
    """
    selected = df[df["Stream"] == stream].copy()
    daily = selected.set_index("Timestamp")[metric].resample("D").mean().dropna()
    if len(daily) < 45:
        raise ValueError("At least 45 daily readings are needed for the forecast view.")

    work = pd.DataFrame({"value": daily})
    for lag in (1, 7, 14, 30):
        work[f"lag_{lag}"] = work["value"].shift(lag)
    work["rolling_7"] = work["value"].shift(1).rolling(7).mean()
    work["rolling_30"] = work["value"].shift(1).rolling(30).mean()
    work = work.join(_calendar_features(work.index))
    feature_cols = [c for c in work.columns if c != "value"]
    training = work.dropna()
    if len(training) < 30:
        raise ValueError("There are not enough complete daily features for this forecast.")

    validation_size = max(14, min(30, len(training) // 5))
    fit_part = training.iloc[:-validation_size]
    validation = training.iloc[-validation_size:]
    model = RandomForestRegressor(
        n_estimators=180, random_state=42, min_samples_leaf=3, max_features=0.8
    )
    model.fit(fit_part[feature_cols], fit_part["value"])
    validation_pred = model.predict(validation[feature_cols])
    mae = mean_absolute_error(validation["value"], validation_pred)
    mape = mean_absolute_percentage_error(validation["value"], validation_pred) * 100
    residual_scale = max(float(np.std(validation["value"] - validation_pred)), mae, 0.01)

    final_model = RandomForestRegressor(
        n_estimators=180, random_state=42, min_samples_leaf=3, max_features=0.8
    )
    final_model.fit(training[feature_cols], training["value"])
    history = list(daily.astype(float).to_numpy())
    last_day = daily.index.max()
    future_index = pd.date_range(last_day + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    predictions = []
    for date in future_index:
        row = {
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "lag_30": history[-30],
            "rolling_7": float(np.mean(history[-7:])),
            "rolling_30": float(np.mean(history[-30:])),
        }
        row.update(_calendar_features(pd.DatetimeIndex([date])).iloc[0].to_dict())
        prediction = max(float(final_model.predict(pd.DataFrame([row])[feature_cols])[0]), 0)
        predictions.append(prediction)
        history.append(prediction)

    forecast = pd.DataFrame({
        "Timestamp": future_index,
        "Forecast": predictions,
        "Lower": np.maximum(np.asarray(predictions) - 1.96 * residual_scale, 0),
        "Upper": np.asarray(predictions) + 1.96 * residual_scale,
    })
    monthly = forecast.assign(Month=forecast["Timestamp"].dt.to_period("M").astype(str)).groupby("Month", as_index=False).agg(
        Forecast=("Forecast", "mean"), Lower=("Lower", "mean"), Upper=("Upper", "mean")
    ).head(12)
    diagnostics = {
        "daily_history": len(daily),
        "validation_days": validation_size,
        "mae": mae,
        "mape": mape,
        "residual_scale": residual_scale,
        "last_observation": last_day,
        "history_start": daily.index.min(),
    }
    return forecast, {**diagnostics, "monthly": monthly}


def digital_twin_projection(df, throughput_change, pressure_change, temperature_change):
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
        projected["projected_pressure_kpa"].between(380, 470),
        "Within illustrative range", "Review condition",
    )
    projected["flow_pressure_signal"] = projected["projected_flow_m3_h"] / projected["projected_pressure_kpa"]
    return projected


def format_delta(value, unit="", decimals=1):
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{decimals}f}{unit}"


def plot_theme(fig, height=390):
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.08, x=0),
        font=dict(family="Arial, sans-serif", color="#263746"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fbfdfd",
        colorway=["#146b70", "#d4773f", "#7a5af8", "#d0a928", "#3d8bca", "#c45568"],
    )
    return fig


# Header and data controls.
st.markdown('<div class="report-kicker">Portfolio project · synthetic demonstration data</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="eyebrow">Water operations playground</div>'
    '<h1>Karoo Basin Water Intelligence</h1>'
    '<p>Patterns, signals and what-if ideas for water monitoring.</p></div>',
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic demo data — for exploration, not plant control."
)

with st.sidebar:
    st.header("Controls")
    demo_path = ensure_demo_data()
    uploaded = st.file_uploader("Upload a compatible CSV", type="csv")
    st.caption("Required columns: " + ", ".join(REQUIRED))
    st.divider()
    st.subheader("Reference bands")
    st.caption("pH 6.0–8.5 · EC < 2.25 mS/cm")
    st.caption("Pressure 380–470 kPa")

try:
    data = load_data(uploaded if uploaded is not None else str(demo_path))
except Exception as exc:
    st.error(f"Could not load the data: {exc}")
    st.stop()

analyzed = detect_anomalies(data)
summary = analyzed.groupby("Timestamp", as_index=False).agg(
    Flow_m3_h=("Flow_m3_h", "mean"),
    Pressure_kPa=("Pressure_kPa", "mean"),
    Temperature_C=("Temperature_C", "mean"),
)

# Persistent report-level KPIs.
latest_time = analyzed["Timestamp"].max()
latest = analyzed[analyzed["Timestamp"] == latest_time]
quality_rate = (analyzed["Quality_Flag"] == "Within screening range").mean() * 100
anomaly_rate = analyzed["Anomaly"].mean() * 100
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Readings", f"{len(analyzed):,}")
k2.metric("Streams", f"{analyzed['Stream'].nunique()}")
k3.metric("Quality in range", f"{quality_rate:.1f}%")
k4.metric("Isolation Forest flags", f"{analyzed['Anomaly'].sum():,}", f"{anomaly_rate:.1f}% of readings")
k5.metric("Latest average flow", f"{latest['Flow_m3_h'].mean():.1f} m³/h")

# Main report sections.
tabs = st.tabs([
    "Dashboard", "Data & coverage", "Live trends", "Water quality",
    "Events & anomalies", "12-month outlook", "What-if lab", "About the model",
])

with tabs[0]:
    st.subheader("What is happening in the water system")
    st.markdown(
        '<div class="callout"><strong>Quick view.</strong> Tap a tab to dig deeper.</div>', unsafe_allow_html=True,
    )
    last_24h = analyzed[analyzed["Timestamp"] >= latest_time - pd.Timedelta(hours=24)]
    flow_change = last_24h["Flow_m3_h"].mean() - analyzed["Flow_m3_h"].mean()
    pressure_change = last_24h["Pressure_kPa"].mean() - analyzed["Pressure_kPa"].mean()
    quality_flags = int((analyzed["Quality_Flag"] != "Within screening range").sum())
    findings = st.columns(3)
    with findings[0]:
        st.markdown('<div class="result"><strong>Operating behaviour</strong>'
                    f"The latest 24-hour average flow is {format_delta(flow_change, ' m³/h')} "
                    "versus the full-period average. Use the Operations tab to see whether that "
                    "movement is consistent across streams.</div>", unsafe_allow_html=True)
    with findings[1]:
        st.markdown('<div class="result"><strong>Quality screening</strong>'
                    f"{quality_flags:,} readings sit outside the simple pH/EC screening rule. "
                    "This is a review queue, not a pass/fail certification.</div>", unsafe_allow_html=True)
    with findings[2]:
        st.markdown('<div class="result"><strong>Multivariable screening</strong>'
                    f"Isolation Forest flags {int(analyzed['Anomaly'].sum()):,} readings. "
                    "A flag means the combination of variables looks unusual relative to this dataset.</div>", unsafe_allow_html=True)

    trend = summary.tail(336)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trend["Timestamp"], y=trend["Flow_m3_h"], name="Average flow", mode="lines"))
    fig.add_trace(go.Scatter(x=trend["Timestamp"], y=trend["Pressure_kPa"], name="Average pressure", mode="lines", yaxis="y2"))
    fig.update_layout(title="Recent operating picture", yaxis=dict(title="Flow (m³/h)"), yaxis2=dict(title="Pressure (kPa)", overlaying="y", side="right"))
    st.plotly_chart(plot_theme(fig, 420), use_container_width=True)
    st.caption("This combined view is for direction and timing. Flow and pressure use different units, so compare their movement rather than their vertical positions.")

with tabs[1]:
    st.subheader("Data coverage and structure")
    d1, d2, d3 = st.columns(3)
    d1.metric("Time span", f"{(data['Timestamp'].max() - data['Timestamp'].min()).days} days")
    d2.metric("Start", data["Timestamp"].min().strftime("%d %b %Y"))
    d3.metric("End", data["Timestamp"].max().strftime("%d %b %Y"))
    coverage = analyzed.groupby("Stream", as_index=False).agg(
        Readings=("Timestamp", "size"), Start=("Timestamp", "min"), End=("Timestamp", "max"),
    )
    st.plotly_chart(plot_theme(px.bar(coverage, x="Stream", y="Readings", color="Stream", title="Readings by stream"), 340), use_container_width=True)
    st.dataframe(coverage, use_container_width=True, hide_index=True)
    st.download_button("Download analysed demonstration data", analyzed.to_csv(index=False), "water_intelligence_analysis.csv", "text/csv")
    st.markdown('<div class="callout warning"><strong>Data provenance:</strong> the default file is synthetic and deterministic. If you upload another file, the same screening rules are applied, but the interpretation should be reviewed against the meaning and units of that source.</div>', unsafe_allow_html=True)

with tabs[2]:
    st.subheader("Live trends: flow, pressure and temperature")
    selected_stream = st.multiselect("Choose streams to display", sorted(analyzed["Stream"].unique()), default=sorted(analyzed["Stream"].unique()))
    op = analyzed[analyzed["Stream"].isin(selected_stream)]
    if op.empty:
        st.info("Choose at least one stream to display the operating charts.")
    else:
        op_hourly = op.groupby("Timestamp", as_index=False).agg(Flow_m3_h=("Flow_m3_h", "mean"), Pressure_kPa=("Pressure_kPa", "mean"), Temperature_C=("Temperature_C", "mean"))
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_theme(px.line(op_hourly.tail(336), x="Timestamp", y="Flow_m3_h", title="Average flow over time", labels={"Flow_m3_h":"Flow (m³/h)"}), 360), use_container_width=True)
        with c2:
            st.plotly_chart(plot_theme(px.line(op_hourly.tail(336), x="Timestamp", y="Pressure_kPa", title="Average pressure over time", labels={"Pressure_kPa":"Pressure (kPa)"}), 360), use_container_width=True)
        st.plotly_chart(plot_theme(px.line(op_hourly.tail(336), x="Timestamp", y="Temperature_C", title="Average temperature over time", labels={"Temperature_C":"Temperature (°C)"}), 330), use_container_width=True)
        seasonal = op.groupby(["Season", "Stream"], as_index=False).agg(
            Flow_m3_h=("Flow_m3_h", "mean"), Pressure_kPa=("Pressure_kPa", "mean")
        )
        st.plotly_chart(plot_theme(px.bar(seasonal, x="Season", y="Flow_m3_h", color="Stream", barmode="group", title="How the seasonal pattern shifts average flow"), 340), use_container_width=True)
        current = op.tail(24)
        flow_std = current["Flow_m3_h"].std()
        pressure_std = current["Pressure_kPa"].std()
        st.markdown(f'<div class="callout"><strong>Interpretation:</strong> across the selected streams, the latest 24 hours have flow variability of {flow_std:.2f} m³/h and pressure variability of {pressure_std:.2f} kPa. Higher variability is a reason to inspect timing, stream-level behaviour and sensor context; it is not by itself evidence of equipment failure.</div>', unsafe_allow_html=True)

with tabs[3]:
    st.subheader("Water-quality screening")
    st.markdown('<div class="callout"><strong>What changes the result?</strong> A reading is marked “Within screening range” only when pH is between 6.0 and 8.5 and EC is below 2.25 mS/cm. If pH moves outside the band, the result becomes a pH review; if EC rises above the threshold while pH remains in range, it becomes a salinity review.</div>', unsafe_allow_html=True)
    q1, q2 = st.columns(2)
    with q1:
        fig = px.scatter(analyzed, x="EC_mS_cm", y="pH", color="Quality_Flag", symbol="Stream", hover_data=["Timestamp", "Salinity_mg_L"], title="pH and electrical conductivity screening")
        fig.add_vline(x=2.25, line_dash="dash", line_color="#d9912f", annotation_text="EC review threshold")
        fig.add_hrect(y0=6, y1=8.5, fillcolor="#159a92", opacity=.08, line_width=0, annotation_text="pH screening band")
        st.plotly_chart(plot_theme(fig, 430), use_container_width=True)
    with q2:
        quality_counts = analyzed["Quality_Flag"].value_counts().rename_axis("Quality_Flag").reset_index(name="Readings")
        st.plotly_chart(plot_theme(px.bar(quality_counts, x="Quality_Flag", y="Readings", color="Quality_Flag", title="Screening result counts"), 430), use_container_width=True)
    st.dataframe(analyzed[["Timestamp", "Stream", "EC_mS_cm", "pH", "Salinity_mg_L", "Quality_Flag"]].sort_values("Timestamp", ascending=False).head(30), use_container_width=True, hide_index=True)

with tabs[4]:
    st.subheader("Events & anomalies")
    st.markdown('<div class="callout warning"><strong>Think of this as a shortlist, not a verdict.</strong> The synthetic data includes labelled rainfall responses, leak-like signatures, pump pressure disturbances and sensor-quality drift so that the app can show how different event shapes appear in the readings. The models then screen for unusual combinations independently of those labels.</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    a1.metric("Isolation Forest", f"{analyzed['Anomaly'].sum():,} flags")
    a2.metric("DBSCAN outliers", f"{analyzed['Cluster_Outlier'].sum():,}")
    a3.metric("Both screens", f"{(analyzed['Anomaly'] & analyzed['Cluster_Outlier']).sum():,}")
    fig = px.scatter(analyzed, x="Timestamp", y="Flow_m3_h", color="Event_Type", symbol="Anomaly", hover_data=["Stream", "Pressure_kPa", "EC_mS_cm", "pH", "Anomaly_Score", "Event_Severity"], title="When unusual patterns and labelled events appear")
    st.plotly_chart(plot_theme(fig, 420), use_container_width=True)
    event_counts = analyzed[analyzed["Event_Type"] != "Baseline variation"]["Event_Type"].value_counts().rename_axis("Event_Type").reset_index(name="Readings")
    e1, e2 = st.columns([1, 1.25])
    with e1:
        st.plotly_chart(plot_theme(px.bar(event_counts, x="Readings", y="Event_Type", color="Event_Type", orientation="h", title="Labelled event windows"), 340), use_container_width=True)
    with e2:
        st.markdown('<div class="result"><strong>Why the shapes are different</strong><br><b>Rainfall response:</b> flow rises while EC and pressure may soften.<br><b>Potential leak signature:</b> flow and pressure fall together, which makes the flow-to-pressure relationship worth checking.<br><b>Pump pressure disturbance:</b> pressure becomes jumpy and flow can dip.<br><b>Sensor-quality drift:</b> quality readings move gradually instead of changing all at once.</div>', unsafe_allow_html=True)
    anomaly_view = analyzed[analyzed["Anomaly"]].sort_values("Anomaly_Score")
    st.markdown(f'<div class="callout"><strong>Investigation cue:</strong> {len(anomaly_view):,} readings were flagged. Start with the most negative anomaly scores, then compare the same timestamp across streams and inspect whether flow and pressure moved together.</div>', unsafe_allow_html=True)
    st.dataframe(anomaly_view[["Timestamp", "Stream", "Flow_m3_h", "Pressure_kPa", "EC_mS_cm", "pH", "Anomaly_Score", "Cluster_Outlier"]].head(40), use_container_width=True, hide_index=True)

with tabs[5]:
    st.subheader("12-month outlook")
    st.markdown('<div class="callout"><strong>Automated reading:</strong> choose a stream and a measure, and the app rebuilds a daily model from the uploaded or demonstration data. It then rolls the model forward for 365 days, summarises the result by month and refreshes the explanation below. This is an analytical forecast, not a promise about future plant behaviour.</div>', unsafe_allow_html=True)
    f1, f2 = st.columns([1, 1])
    with f1:
        forecast_stream = st.selectbox("Stream to forecast", sorted(analyzed["Stream"].unique()), key="forecast_stream")
    with f2:
        forecast_metric = st.selectbox(
            "Reading to forecast",
            ["Flow_m3_h", "Pressure_kPa", "Temperature_C", "EC_mS_cm"],
            format_func=lambda value: {
                "Flow_m3_h": "Flow (m³/h)",
                "Pressure_kPa": "Pressure (kPa)",
                "Temperature_C": "Temperature (°C)",
                "EC_mS_cm": "Electrical conductivity (mS/cm)",
            }[value],
            key="forecast_metric",
        )
    try:
        forecast, forecast_info = forecast_next_12_months(analyzed, forecast_stream, forecast_metric)
        monthly = forecast_info["monthly"]
        history_daily = analyzed[analyzed["Stream"] == forecast_stream].set_index("Timestamp")[forecast_metric].resample("D").mean().dropna().reset_index()
        metric_labels = {
            "Flow_m3_h": ("Flow", "m³/h"),
            "Pressure_kPa": ("Pressure", "kPa"),
            "Temperature_C": ("Temperature", "°C"),
            "EC_mS_cm": ("Electrical conductivity", "mS/cm"),
        }
        metric_name, metric_unit = metric_labels[forecast_metric]
        last_value = float(history_daily[forecast_metric].iloc[-1])
        first_month = float(monthly["Forecast"].iloc[0])
        last_month = float(monthly["Forecast"].iloc[-1])
        direction = "higher" if last_month > first_month else "lower" if last_month < first_month else "broadly stable"
        pct_change = ((last_month - first_month) / first_month * 100) if first_month else 0
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Last daily reading", f"{last_value:.2f} {metric_unit}")
        q2.metric("First forecast month", f"{first_month:.2f} {metric_unit}")
        q3.metric("Last forecast month", f"{last_month:.2f} {metric_unit}", f"{pct_change:+.1f}% vs first month")
        q4.metric("Validation error", f"{forecast_info['mape']:.1f}% MAPE", f"{forecast_info['mae']:.2f} {metric_unit} MAE")

        history_plot = history_daily.tail(180).rename(columns={forecast_metric: "Observed"})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history_plot["Timestamp"], y=history_plot["Observed"], name="Observed", mode="lines", line=dict(color="#146b70", width=2)))
        fig.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Upper"], name="Upper uncertainty", mode="lines", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Lower"], name="Forecast range", mode="lines", fill="tonexty", fillcolor="rgba(121,196,180,.22)", line=dict(width=0)))
        fig.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Forecast"], name="Forecast", mode="lines", line=dict(color="#d4773f", width=2.5)))
        fig.update_layout(title=f"Daily observed readings and 365-day forecast · {forecast_stream}", yaxis_title=f"{metric_name} ({metric_unit})")
        st.plotly_chart(plot_theme(fig, 470), use_container_width=True)

        c1, c2 = st.columns([1.3, 1])
        with c1:
            monthly_fig = go.Figure()
            monthly_fig.add_trace(go.Bar(x=monthly["Month"], y=monthly["Forecast"], name="Monthly forecast", marker_color="#146b70"))
            monthly_fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Upper"], name="Upper", mode="lines", line=dict(color="#d4773f", dash="dot")))
            monthly_fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Lower"], name="Lower", mode="lines", line=dict(color="#d4773f", dash="dot")))
            monthly_fig.update_layout(title="Monthly outlook", yaxis_title=f"Average {metric_name.lower()} ({metric_unit})")
            st.plotly_chart(plot_theme(monthly_fig, 380), use_container_width=True)
        with c2:
            st.markdown(f'<div class="result"><strong>What this model is saying</strong>The selected stream’s forecast is {direction} across the outlook window, moving {pct_change:+.1f}% from the first to the last forecast month. The model learns from {forecast_info["daily_history"]} daily observations and was checked against the last {forecast_info["validation_days"]} days before being refit on the full history.</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result"><strong>How to interpret the band</strong>The shaded range is built from recent validation error. A wider band means the historical model has been less precise; it is not a guarantee that the real reading will stay inside the band.</div>', unsafe_allow_html=True)
            st.download_button("Download 12-month forecast", forecast.to_csv(index=False), f"{forecast_stream}_{forecast_metric}_12_month_forecast.csv", "text/csv")
    except ValueError as exc:
        st.info(str(exc))

with tabs[6]:
    st.subheader("Digital twin-inspired scenario lab")
    st.markdown('<div class="callout"><strong>Purpose:</strong> this is a transparent what-if calculation. It adjusts the historical baseline by the values you choose, then shows which outputs move and whether the illustrative pressure screen changes status.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    throughput = c1.slider("Throughput change (%)", -20, 20, 0, help="Directly scales projected flow relative to the baseline.")
    pressure = c2.slider("Pressure offset (kPa)", -60, 60, 0, help="Adds the selected offset to projected pressure.")
    temperature = c3.slider("Temperature offset (°C)", -5, 5, 0, help="Adds the selected offset to projected temperature.")
    projection = digital_twin_projection(analyzed, throughput, pressure, temperature)
    baseline_flow = projection["flow_m3_h"].mean()
    projected_flow = projection["projected_flow_m3_h"].mean()
    baseline_pressure = projection["pressure_kpa"].mean()
    projected_pressure = projection["projected_pressure_kpa"].mean()
    in_range = (projection["pressure_status"] == "Within illustrative range").mean() * 100
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Projected flow", f"{projected_flow:.1f} m³/h", format_delta(projected_flow - baseline_flow, " m³/h"))
    s2.metric("Projected pressure", f"{projected_pressure:.1f} kPa", format_delta(projected_pressure - baseline_pressure, " kPa"))
    s3.metric("Projected temperature", f"{projection['projected_temperature_c'].mean():.1f} °C", format_delta(temperature, " °C"))
    s4.metric("Pressure screen in range", f"{in_range:.1f}%")
    st.markdown(f'<div class="result"><strong>Scenario explanation</strong> Changing throughput by {throughput:+.0f}% changes projected flow by the same proportional amount in this simplified model. The {pressure:+.0f} kPa pressure offset shifts every projected pressure point by the same amount, so the pressure-screen result changes only when that shift pushes points across the illustrative 380–470 kPa range. Temperature is shown as a separate contextual variable and does not currently alter flow or pressure.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=projection["Timestamp"], y=projection["flow_m3_h"], name="Baseline"))
        fig.add_trace(go.Scatter(x=projection["Timestamp"], y=projection["projected_flow_m3_h"], name="Scenario"))
        st.plotly_chart(plot_theme(fig.update_layout(title="Baseline versus scenario flow", yaxis_title="Flow (m³/h)"), 370), use_container_width=True)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=projection["Timestamp"], y=projection["pressure_kpa"], name="Baseline"))
        fig.add_trace(go.Scatter(x=projection["Timestamp"], y=projection["projected_pressure_kpa"], name="Scenario"))
        fig.add_hrect(y0=380, y1=470, fillcolor="#159a92", opacity=.08, line_width=0)
        st.plotly_chart(plot_theme(fig.update_layout(title="Baseline versus scenario pressure", yaxis_title="Pressure (kPa)"), 370), use_container_width=True)
    status_counts = projection["pressure_status"].value_counts().rename_axis("Status").reset_index(name="Hours")
    st.plotly_chart(plot_theme(px.bar(status_counts, x="Status", y="Hours", color="Status", title="Illustrative pressure-screen status"), 320), use_container_width=True)

with tabs[7]:
    st.subheader("Methods, assumptions and limitations")
    st.markdown("""
    **Data preparation.** The app validates the required columns, parses timestamps, derives an illustrative salinity proxy from EC, and assigns a simple screening label.

    **Isolation Forest.** The model looks for observations that are unusual across flow, pressure, EC and pH after standardisation. The contamination setting is fixed at 3% for this portfolio demonstration, not calibrated to a real operating site.

    **DBSCAN.** This groups dense observations in the same standardised feature space. Points labelled as noise are shown as a second exploratory outlier view.

    **Forecast view.** The app uses lagged flow and a rolling average with a Random Forest regressor to demonstrate a reproducible modelling workflow. It is not a validated demand forecast and does not include external drivers.

    **Digital twin-inspired view.** The scenario lab applies explicit arithmetic changes to a historical baseline. It is intentionally transparent so that a reader can see exactly what each slider changes; it is not connected to live equipment or a physics-based simulator.
    """)
    st.markdown('<div class="callout warning"><strong>Responsible use:</strong> synthetic values, simplified thresholds and exploratory machine-learning outputs are included for portfolio demonstration only. Do not use this app to make environmental, safety, maintenance or production decisions.</div>', unsafe_allow_html=True)
    st.code("Required columns: " + ", ".join(REQUIRED))

st.divider()
st.caption("Portfolio note: this project demonstrates reproducible data preparation, visualisation, anomaly screening and scenario modelling using synthetic demonstration data.")
