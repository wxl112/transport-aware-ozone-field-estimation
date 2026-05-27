"""Generate a small synthetic dataset for repository tests and tutorials."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


def make_coordinates(num_nodes: int) -> np.ndarray:
    """Create a compact pseudo-urban grid around Chengdu."""
    rows = int(np.ceil(np.sqrt(num_nodes)))
    cols = int(np.ceil(num_nodes / rows))
    coords = []
    for row in range(rows):
        for col in range(cols):
            if len(coords) >= num_nodes:
                break
            lon = 104.00 + 0.018 * col + 0.009 * (row % 2)
            lat = 30.55 + 0.016 * row
            coords.append((lon, lat))
    return np.asarray(coords, dtype=np.float32)


def generate_dataset(
    output_dir: Path,
    num_days: int = 96,
    num_nodes: int = 80,
    num_features: int = 10,
    seed: int = 42,
) -> None:
    """Generate synthetic exogenous drivers and two-channel pollutant targets."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    coords = make_coordinates(num_nodes)
    day = np.arange(num_days, dtype=np.float32)
    seasonal = np.sin(2.0 * np.pi * day / 30.0)
    weekly = np.sin(2.0 * np.pi * day / 7.0)
    lon_centered = coords[:, 0] - coords[:, 0].mean()
    lat_centered = coords[:, 1] - coords[:, 1].mean()
    urban_core = np.exp(-((lon_centered / 0.18) ** 2 + (lat_centered / 0.16) ** 2))

    X = np.zeros((num_days, num_nodes, num_features), dtype=np.float32)
    y_raw = np.zeros((num_days, num_nodes, 2), dtype=np.float32)

    for t in range(num_days):
        wind_angle = 0.8 * seasonal[t] + 0.3 * weekly[t]
        wind_speed = 2.0 + 0.8 * np.cos(2.0 * np.pi * t / 18.0) + 0.2 * rng.normal(size=num_nodes)
        wind_speed = np.clip(wind_speed, 0.1, None)
        wind_sin = np.sin(wind_angle + 0.25 * lon_centered + 0.1 * rng.normal(size=num_nodes))
        wind_cos = np.cos(wind_angle + 0.25 * lat_centered + 0.1 * rng.normal(size=num_nodes))
        temperature = 24.0 + 7.0 * seasonal[t] + 1.5 * lat_centered + rng.normal(0.0, 0.5, size=num_nodes)
        humidity = 65.0 - 10.0 * seasonal[t] + rng.normal(0.0, 1.0, size=num_nodes)
        traffic = 1.0 + 0.7 * urban_core + 0.1 * weekly[t] + rng.normal(0.0, 0.05, size=num_nodes)
        elevation = 500.0 + 80.0 * lat_centered + 40.0 * rng.normal(size=num_nodes)
        road_density = 0.5 + 0.8 * urban_core
        day_sin = np.full(num_nodes, np.sin(2.0 * np.pi * t / 365.0))
        day_cos = np.full(num_nodes, np.cos(2.0 * np.pi * t / 365.0))

        X[t, :, 0] = wind_speed
        X[t, :, 1] = wind_sin
        X[t, :, 2] = wind_cos
        X[t, :, 3] = temperature
        X[t, :, 4] = humidity
        X[t, :, 5] = traffic
        X[t, :, 6] = elevation
        X[t, :, 7] = road_density
        X[t, :, 8] = day_sin
        X[t, :, 9] = day_cos

        transported_signal = np.roll(urban_core, shift=t % 5)
        ozone = (
            55.0
            + 1.6 * temperature
            - 0.18 * humidity
            + 8.0 * traffic
            + 3.0 * transported_signal
            + 2.0 * wind_cos
            + rng.normal(0.0, 3.0, size=num_nodes)
        )
        pm25 = (
            30.0
            + 10.0 * traffic
            + 0.05 * humidity
            - 1.5 * wind_speed
            + rng.normal(0.0, 2.0, size=num_nodes)
        )
        y_raw[t, :, 0] = np.clip(pm25, 1.0, None)
        y_raw[t, :, 1] = np.clip(ozone, 1.0, None)

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_x.fit_transform(X.reshape(-1, num_features)).reshape(X.shape).astype(np.float32)
    y_scaled = scaler_y.fit_transform(y_raw.reshape(-1, 2)).reshape(y_raw.shape).astype(np.float32)

    np.savez_compressed(
        output_dir / "stgnn_dataset.npz",
        X=X_scaled,
        y=y_scaled,
        X_geo=coords,
    )
    meta = {
        "region_ids": [f"synthetic_cell_{idx:04d}" for idx in range(num_nodes)],
        "dates": [f"2023-01-{idx + 1:02d}" for idx in range(min(num_days, 31))]
        + [f"2023-02-{idx - 30:02d}" for idx in range(31, min(num_days, 59))]
        + [f"2023-day-{idx + 1:03d}" for idx in range(59, num_days)],
        "T": num_days,
        "N": num_nodes,
        "F": num_features,
        "feature_names": [
            "wind_speed",
            "wind_sin",
            "wind_cos",
            "temperature",
            "relative_humidity",
            "traffic_intensity",
            "elevation",
            "road_density",
            "day_sin",
            "day_cos",
        ],
        "target_names": ["PM2.5", "O3"],
        "wind_indices": [0, 1, 2],
        "note": "Synthetic data for code testing only; not used in the manuscript results.",
    }
    scalers = {"scaler_x": scaler_x, "scaler_y": scaler_y}
    with (output_dir / "meta.pkl").open("wb") as file:
        pickle.dump(meta, file)
    with (output_dir / "scalers.pkl").open("wb") as file:
        pickle.dump(scalers, file)

    print(f"Synthetic dataset written to {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the public synthetic ozone graph dataset.")
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--num-days", type=int, default=96)
    parser.add_argument("--num-nodes", type=int, default=80)
    parser.add_argument("--num-features", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        output_dir=Path(args.output_dir),
        num_days=args.num_days,
        num_nodes=args.num_nodes,
        num_features=args.num_features,
        seed=args.seed,
    )
