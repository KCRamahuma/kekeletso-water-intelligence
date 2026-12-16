"""Generate richer synthetic water-monitoring data for local portfolio demonstration only.

The events are deliberately labelled so that the app can explain why a reading
looks unusual. They are not measurements from a real site.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "synthetic_water_data.csv"


def main() -> Path:
    rng = np.random.default_rng(42)
    # Five years of 6-hour readings keeps the demo detailed without producing a
    # needlessly large repository file.
    periods = 4 * 365 * 5
    timestamps = pd.date_range("2021-01-01", periods=periods, freq="6h")
    streams = ["Treatment_Inlet", "Distribution_Line", "Storage_Outlet"]
    rows = []

    day = (timestamps - timestamps[0]).total_seconds().to_numpy() / 86400
    hour = timestamps.hour.to_numpy()
    day_of_year = timestamps.dayofyear.to_numpy()
    rainy_season = np.isin(timestamps.month.to_numpy(), [1, 2, 3])
    dry_season = np.isin(timestamps.month.to_numpy(), [6, 7, 8])

    event_windows = [
        ("2021-02-12 06:00", "2021-02-17 18:00", "Rainfall response", "Moderate"),
        ("2021-09-04 06:00", "2021-09-06 18:00", "Potential leak signature", "High"),
        ("2022-01-21 00:00", "2022-01-28 18:00", "Rainfall response", "Moderate"),
        ("2022-07-13 06:00", "2022-07-15 18:00", "Pump pressure disturbance", "High"),
        ("2022-11-06 12:00", "2022-11-08 06:00", "Potential leak signature", "High"),
        ("2023-03-18 00:00", "2023-03-24 18:00", "Rainfall response", "Moderate"),
        ("2023-10-11 06:00", "2023-10-16 18:00", "Sensor-quality drift", "Low"),
        ("2024-02-03 06:00", "2024-02-09 18:00", "Rainfall response", "Moderate"),
        ("2024-06-22 00:00", "2024-06-25 18:00", "Pump pressure disturbance", "High"),
        ("2024-12-08 06:00", "2024-12-12 18:00", "Potential leak signature", "High"),
        ("2025-01-26 00:00", "2025-02-02 18:00", "Rainfall response", "Moderate"),
        ("2025-08-14 06:00", "2025-08-17 18:00", "Sensor-quality drift", "Low"),
        ("2025-11-02 06:00", "2025-11-05 18:00", "Potential leak signature", "High"),
    ]
    parsed_events = [
        (pd.Timestamp(start), pd.Timestamp(end), label, severity)
        for start, end, label, severity in event_windows
    ]

    for stream_idx, stream in enumerate(streams):
        phase = stream_idx * 0.8
        daily_cycle = 1.8 * np.sin(2 * np.pi * hour / 24 + phase)
        annual_cycle = 2.8 * np.sin(2 * np.pi * day_of_year / 365.25 + phase)
        multi_month_cycle = 1.2 * np.sin(2 * np.pi * day / 45 + phase)

        flow = 35 + daily_cycle + annual_cycle + multi_month_cycle + rng.normal(0, 0.9, periods)
        pressure = 420 + 14 * np.sin(2 * np.pi * day / 18 + phase) + rng.normal(0, 5, periods)
        ec = 1.12 + 0.07 * np.sin(2 * np.pi * day / 35 + phase) + rng.normal(0, 0.035, periods)
        ph = 7.2 + 0.10 * np.sin(2 * np.pi * day / 28 + phase) + rng.normal(0, 0.045, periods)
        temperature = 20 + 6.5 * np.sin(2 * np.pi * day_of_year / 365.25 + phase) + rng.normal(0, 0.55, periods)

        # Seasonal context: wet-season inflow increases flow and dilutes EC;
        # winter dryness nudges demand and pressure in the opposite direction.
        flow[rainy_season] += 3.8
        pressure[rainy_season] -= 7
        ec[rainy_season] -= 0.12
        flow[dry_season] -= 1.6
        pressure[dry_season] += 5
        ec[dry_season] += 0.08

        event_labels = np.full(periods, "Baseline variation", dtype=object)
        event_severity = np.full(periods, "Baseline", dtype=object)
        for start, end, label, severity in parsed_events:
            mask = (timestamps >= start) & (timestamps <= end)
            event_labels[mask] = label
            event_severity[mask] = severity
            if label == "Rainfall response":
                flow[mask] += 6.0 + stream_idx * 0.7
                pressure[mask] -= 18
                ec[mask] -= 0.20
                ph[mask] -= 0.05
            elif label == "Potential leak signature":
                flow[mask] *= 0.58 if stream_idx != 2 else 0.72
                pressure[mask] -= 65
                ec[mask] += 0.18
            elif label == "Pump pressure disturbance":
                flow[mask] *= 0.82
                pressure[mask] += np.where(np.arange(mask.sum()) % 2 == 0, 58, -48)
            elif label == "Sensor-quality drift":
                ec[mask] += np.linspace(0.0, 0.55, mask.sum())
                ph[mask] += np.linspace(0.0, 0.8, mask.sum())

        for i, ts in enumerate(timestamps):
            rows.append({
                "Stream": stream,
                "Timestamp": ts,
                "Flow_m3_h": max(flow[i], 0.1),
                "Pressure_kPa": max(pressure[i], 1),
                "EC_mS_cm": max(ec[i], 0.01),
                "pH": ph[i],
                "Temperature_C": temperature[i],
                "Season": "Rainy season" if rainy_season[i] else "Dry season" if dry_season[i] else "Transition",
                "Event_Type": event_labels[i],
                "Event_Severity": event_severity[i],
                "Na_mg_L": 110 + rng.normal(0, 4),
                "Cl_mg_L": 160 + rng.normal(0, 6),
                "Ca_mg_L": 55 + rng.normal(0, 3),
                "Mg_mg_L": 25 + rng.normal(0, 2),
                "SO4_mg_L": 45 + rng.normal(0, 3),
                "TDS_mg_L": 720 + rng.normal(0, 15),
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    return OUT


if __name__ == "__main__":
    print(f"Wrote {len(pd.read_csv(main())):,} synthetic rows to {OUT}")
