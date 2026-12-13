# Karoo Basin Water Intelligence — portfolio staging project

This repository is a cleaned portfolio version of a Streamlit water-management and analytics prototype developed from an academic engineering project.

## What the application demonstrates

- A digital twin-inspired process view with illustrative scenario controls
- Water-quality calculations using electrical conductivity, sodium adsorption ratio and pH
- Operational monitoring of flow, pressure and temperature
- Isolation Forest and DBSCAN-based anomaly detection
- Leak-screening logic using flow and pressure patterns
- Random Forest-based exploratory water-demand forecasting
- Carbon-footprint calculations for water treatment and transport
- Synthetic geological-data exploration

## Data note

The original dummy data is not available. `generate_demo_data.py` creates a **synthetic demonstration dataset** with the column structure expected by the app. It is not field data, does not represent a real site and must not be described as measured Karoo Basin data.

The app should be presented as an academic/portfolio prototype, not as a deployed industrial monitoring system or a validated environmental decision tool.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_demo_data.py
streamlit run app.py
```

Upload `data/synthetic_water_data.csv` in the app sidebar.

## Before publishing

- Test the cleaned application against the synthetic data.
- Remove private student IDs, collaborator names and course-only attribution unless all contributors agree to publication.
- Replace external image links with openly licensed assets or remove them.
- Add screenshots and a short explanation of the analytical limitations.
- Do not upload workplace data, SAP exports, internal screenshots or confidential information.

The original team/assignment source is kept outside this publishable folder and is not intended for public upload without contributor permission.
