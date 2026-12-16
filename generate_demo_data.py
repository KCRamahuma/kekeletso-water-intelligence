"""Generate clearly labelled synthetic data for local demonstration only."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "synthetic_water_data.csv"


def main() -> Path:
    """Write deterministic synthetic data and return its output path."""
    rng = np.random.default_rng(42)
    # One year of hourly history gives the forecasting tab enough seasonal
    # context to demonstrate a longer-horizon model responsibly.
    periods = 24 * 365
    streams = ["Treatment_Inlet", "Distribution_Line", "Storage_Outlet"]
    timestamps = pd.date_range("2024-01-01", periods=periods, freq="h")
    rows = []

    for stream_idx, stream in enumerate(streams):
        phase = stream_idx * 0.7
        hour = timestamps.hour.to_numpy()
        day = np.arange(periods) / 24
        seasonal = 2.0 * np.sin(2 * np.pi * day / 30 + phase)
        daily = 1.2 * np.sin(2 * np.pi * hour / 24 + phase)
        flow = 35 + 4 * seasonal + 2 * daily + rng.normal(0, 0.8, periods)
        pressure = 420 + 18 * np.sin(2 * np.pi * day / 14 + phase) + rng.normal(0, 4, periods)
        ec = 1.1 + 0.08 * np.sin(2 * np.pi * day / 21 + phase) + rng.normal(0, 0.03, periods)
        ph = 7.2 + 0.12 * np.sin(2 * np.pi * day / 18 + phase) + rng.normal(0, 0.04, periods)
        temperature = 20 + 5 * np.sin(2 * np.pi * day / 90 + phase) + rng.normal(0, 0.5, periods)

        anomaly_idx = rng.choice(periods, size=24, replace=False)
        flow[anomaly_idx] *= rng.choice([0.55, 1.45], size=len(anomaly_idx))
        pressure[anomaly_idx] += rng.choice([-70, 70], size=len(anomaly_idx))
        ec[anomaly_idx] += rng.choice([-0.35, 0.45], size=len(anomaly_idx))

        for i, ts in enumerate(timestamps):
            rows.append({
                "Stream": stream,
                "Timestamp": ts,
                "Flow_m3_h": max(flow[i], 0.1),
                "Pressure_kPa": max(pressure[i], 1),
                "EC_mS_cm": max(ec[i], 0.01),
                "pH": ph[i],
                "Temperature_C": temperature[i],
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
