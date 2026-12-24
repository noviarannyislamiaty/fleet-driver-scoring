"""Signal processing: gap-aware resampling, smoothing and jerk."""
from __future__ import annotations

import numpy as np
import pandas as pd


def resample_1hz(trip: pd.DataFrame, max_fill_s: int = 5) -> pd.DataFrame:
    """Reindex a single trip to a regular 1 Hz grid, interpolating short dropouts."""
    trip = trip.sort_values("ts").drop_duplicates("ts")
    grid = np.arange(int(trip.ts.iloc[0]), int(trip.ts.iloc[-1]) + 1)
    out = trip.set_index("ts").reindex(grid)
    num = ["lat", "lon", "speed_kmh", "ax", "ay", "speed_limit_kmh", "engine_on"]
    num = [c for c in num if c in out.columns]
    out[num] = out[num].interpolate(limit=max_fill_s, limit_area="inside")
    other = [c for c in out.columns if c not in num]
    out[other] = out[other].ffill(limit=max_fill_s)
    out["interpolated"] = ~np.isin(grid, trip.ts.values)
    out = out.dropna(subset=["speed_kmh", "ax", "ay"]).reset_index().rename(columns={"index": "ts"})
    return out


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    """Centred rolling median; removes single-sample spikes (potholes)."""
    if window <= 1:
        return np.asarray(x, dtype=float)
    return pd.Series(x, dtype=float).rolling(window, center=True, min_periods=1).median().to_numpy()


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x, dtype=float).rolling(window, center=True, min_periods=1).mean().to_numpy()


def jerk(accel: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """First difference of acceleration (m/s^3), same length as input."""
    a = np.asarray(accel, dtype=float)
    if len(a) < 2:
        return np.zeros_like(a)
    return np.concatenate([[0.0], np.diff(a) / dt])


def add_derived(trip: pd.DataFrame, smooth_window: int = 3) -> pd.DataFrame:
    """Add smoothed accelerations, jerk and speed in m/s to a 1 Hz trip frame."""
    df = trip.copy()
    df["ax_s"] = rolling_median(df["ax"].to_numpy(), smooth_window)
    df["ay_s"] = rolling_median(df["ay"].to_numpy(), smooth_window)
    df["speed_s"] = rolling_mean(df["speed_kmh"].to_numpy(), 3)
    df["jerk"] = jerk(df["ax_s"].to_numpy())
    df["v_mps"] = df["speed_s"] / 3.6
    return df
