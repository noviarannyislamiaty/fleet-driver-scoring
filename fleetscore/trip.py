"""Process one trip's pings into derived signals, events and a feature summary."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DetectionConfig, FuelConfig
from .events import detect_events, runs
from .signals import add_derived, resample_1hz

REQUIRED_COLUMNS = ["ts", "speed_kmh", "ax", "ay", "speed_limit_kmh"]


def validate_pings(pings: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in pings.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if len(pings) < 30:
        raise ValueError("a trip needs at least 30 pings (30 s at 1 Hz)")
    if (pings["speed_kmh"] < 0).any():
        raise ValueError("speed_kmh must be non-negative")


def process_trip(pings: pd.DataFrame, cfg: DetectionConfig = DetectionConfig(),
                 fuel: FuelConfig = FuelConfig()):
    """Return (derived 1 Hz frame, events frame, summary dict) for a single trip."""
    validate_pings(pings)
    p = pings.copy()
    for col, default in (("road_type", "unknown"), ("engine_on", 1), ("lat", 0.0), ("lon", 0.0)):
        if col not in p:
            p[col] = default
    d = add_derived(resample_1hz(p), cfg.smooth_window_s)
    ev = detect_events(d, cfg)
    v = d["v_mps"].to_numpy()
    moving = d["speed_s"].to_numpy() >= cfg.idle_speed_kmh
    km_by_road = (d.assign(m=v / 1000).groupby("road_type")["m"].sum()).to_dict()
    idle_runs = [e - s for s, e in runs(~moving)]
    excess_idle = float(sum(max(0, r - fuel.policy_idle_s) for r in idle_runs))
    over = d["speed_s"].to_numpy() > d["speed_limit_kmh"].to_numpy() * cfg.speeding_ratio
    summary = {
        "start_ts": int(d.ts.iloc[0]), "end_ts": int(d.ts.iloc[-1]),
        "duration_s": int(d.ts.iloc[-1] - d.ts.iloc[0] + 1),
        "distance_km": float(v.sum() / 1000), "moving_s": int(moving.sum()),
        "idle_s": int((~moving).sum()), "excess_idle_s": excess_idle,
        "max_speed_kmh": float(d["speed_s"].max()),
        "mean_moving_speed_kmh": float(d.loc[moving, "speed_s"].mean()) if moving.any() else 0.0,
        "over_limit_share": float(over[moving].mean()) if moving.any() else 0.0,
        "max_over_limit_ratio": float((d["speed_s"] / d["speed_limit_kmh"].clip(lower=1)).max()),
        "jerk_std": float(d["jerk"].std()), "ay_std": float(d["ay_s"].std()),
        "interpolated_share": float(d["interpolated"].mean()),
        "km_urban": float(km_by_road.get("urban", 0.0)),
        "km_arterial": float(km_by_road.get("arterial", 0.0)),
        "km_highway": float(km_by_road.get("highway", 0.0)),
        "km_unknown": float(km_by_road.get("unknown", 0.0)),
    }
    for t in ("harsh_brake", "harsh_accel", "harsh_corner", "speeding", "erratic", "idling"):
        summary[f"n_{t}"] = int((ev.type == t).sum())
    summary["start_hour"] = int((summary["start_ts"] // 3600) % 24)
    return d, ev, summary


def process_fleet(pings: pd.DataFrame, trip_col: str = "trip_id",
                  cfg: DetectionConfig = DetectionConfig(), fuel: FuelConfig = FuelConfig()):
    """Process every trip; returns (trips DataFrame, events DataFrame)."""
    rows, evs = [], []
    for tid, g in pings.groupby(trip_col, sort=False):
        _, ev, s = process_trip(g, cfg, fuel)
        s.update({"trip_id": tid, "driver_id": g["driver_id"].iloc[0],
                  "vehicle_id": g["vehicle_id"].iloc[0]})
        rows.append(s)
        ev = ev.assign(trip_id=tid, driver_id=s["driver_id"])
        evs.append(ev)
    trips = pd.DataFrame(rows)
    events = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame()
    return trips, events
