# Karoo Basin Water Intelligence

Hi, I’m Kekeletso. This is a Streamlit project I developed from an academic Chemical Engineering project. I built it to explore how Python, data analysis and machine learning can be used to monitor water-related process information and support operational decision-making.

The app includes:

- Water-quality screening using pH and electrical conductivity
- Monitoring of flow, pressure and temperature
- Exploratory anomaly detection using Isolation Forest and DBSCAN
- Basic leak-screening logic based on flow and pressure patterns
- Exploratory water-demand forecasting using Random Forest
- A simple carbon-footprint calculation for water treatment and transport
- A digital twin-inspired process view with illustrative what-if scenarios

The digital twin section is a simplified portfolio prototype. It shows how a virtual process view could be used to compare baseline behaviour with an illustrative scenario. It is not connected to live equipment and should not be treated as a validated industrial digital twin.

## About the data

The original dummy data used for the academic project was no longer available, so I created a synthetic demonstration dataset with the same column structure expected by the app. The data is not measured field data and does not represent a real Karoo Basin site.

The synthetic data generator is included in `generate_demo_data.py`. It creates data for three example water streams and includes a few clearly labelled disturbances so that the anomaly-detection features can be demonstrated.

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
