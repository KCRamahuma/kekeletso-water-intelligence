# Karoo Basin Water Intelligence

Hi, I’m Kekeletso. This is a Streamlit project I developed from an academic Chemical Engineering project. I built it to explore how Python, data analysis and machine learning can be used to monitor water-related process information and support operational decision-making.

The app is meant to feel like a water-operations playground rather than a formal report. You can move between the dashboard, trends, quality checks, event investigation, forecasts and what-if controls to see how the story changes.

- A visual dashboard with headline findings and operating context
- Data coverage and data-provenance checks
- Seasonal flow patterns and labelled event windows
- Water-quality screening using pH and electrical conductivity
- Monitoring of flow, pressure and temperature
- Exploratory anomaly detection using Isolation Forest and DBSCAN
- Event examples for rainfall response, potential leak signatures, pump pressure disturbances and sensor-quality drift
- A 12-month outlook for flow, pressure, temperature or electrical conductivity using a daily Random Forest model
- Forecast validation error and uncertainty bands so the result is not presented as a certainty
- A digital twin-inspired process view with illustrative what-if scenarios
- Method and limitation notes written alongside the results

The digital twin section is a simplified portfolio prototype. It shows how a virtual process view could be used to compare baseline behaviour with an illustrative scenario. It is not connected to live equipment and should not be treated as a validated industrial digital twin.

The outlook tab is refreshed automatically when a compatible CSV is uploaded. It uses recent daily readings, lagged values and calendar signals to generate a 365-day projection, then summarises the first twelve forecast months. The validation error and shaded forecast band are included to show how uncertain a long-range projection can be.

## About the data

The original dummy data used for the academic project was no longer available, so I created a synthetic demonstration dataset with the same column structure expected by the app. The data is not measured field data and does not represent a real Karoo Basin site.

The synthetic data generator is included in `generate_demo_data.py`. It creates five years of 6-hour readings for three example water streams. It includes seasonal wet/dry patterns and labelled event windows so that the anomaly-detection and forecasting features have something more interesting to explore.

## How to run the app

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_demo_data.py
streamlit run app.py
```

The app will open in your browser. You can use the generated `synthetic_water_data.csv` file or upload another CSV with the required columns:

```text
Stream
Timestamp
Flow_m3_h
Pressure_kPa
EC_mS_cm
pH
Temperature_C
```

## What I learned from the project

This project helped me practise data preparation, visualisation, machine-learning methods and dashboard development. It also helped me connect my Chemical Engineering background with my growing interest in data analytics, manufacturing operations and process improvement.

## Limitations

This is an academic and portfolio project. The results are exploratory and should not be used to make environmental, safety or operational decisions. The app does not use confidential workplace information, SAP data or live industrial data.

## Tools used

Python, pandas, NumPy, Plotly, scikit-learn and Streamlit.
