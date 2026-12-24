"""Trip segmentation from a raw ping stream and stop detection within trips."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import runs


def segment_trips(pings: pd.DataFrame, gap_s: int = 180) -> pd.DataFrame:
    """Assign `seg_trip_id` per vehicle: a new trip starts after a ping gap > gap_s
    (engine off / parked). Uses only vehicle_id and ts, never any provided trip_id."""
    df = pings.sort_values(["vehicle_id", "ts"]).copy()
    new = (df["vehicle_id"] != df["vehicle_id"].shift()) | (df["ts"].diff() > gap_s)
    num = new.cumsum()
    df["seg_trip_id"] = df["vehicle_id"] + "-S" + num.astype(str).str.zfill(5)
    return df


def segmentation_accuracy(df: pd.DataFrame) -> dict:
    """Compare segmented trips with the simulator's trip_id (ground truth)."""
    pairs = df.groupby("seg_trip_id")["trip_id"].agg(lambda s: s.mode().iloc[0])
    purity = df.groupby("seg_trip_id")["trip_id"].agg(lambda s: (s == s.mode().iloc[0]).mean())
    return {"n_true_trips": int(df.trip_id.nunique()), "n_segmented": int(df.seg_trip_id.nunique()),
            "exact_one_to_one": bool(pairs.is_unique and len(pairs) == df.trip_id.nunique()),
            "min_purity": float(purity.min())}


def detect_stops(trip: pd.DataFrame, speed_kmh: float = 2.0, min_s: int = 30) -> pd.DataFrame:
    """Stationary periods inside a trip (1 Hz frame with ts, speed_kmh, lat, lon)."""
    spd = trip["speed_kmh"].to_numpy()
    ts = trip["ts"].to_numpy()
    rows = []
    for s, e in runs(spd < speed_kmh):
        dur = int(ts[e - 1] - ts[s] + 1)
        if dur >= min_s:
            rows.append({"start_ts": int(ts[s]), "end_ts": int(ts[e - 1]) + 1, "duration_s": dur,
                         "lat": float(trip["lat"].iloc[s]), "lon": float(trip["lon"].iloc[s])})
    return pd.DataFrame(rows, columns=["start_ts", "end_ts", "duration_s", "lat", "lon"])
