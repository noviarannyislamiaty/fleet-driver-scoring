"""Threshold + debounce event detection on a processed (1 Hz, smoothed) trip."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DetectionConfig


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as (start, end_exclusive) index pairs."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def debounce(intervals, min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    """Merge intervals separated by < merge_gap, then drop those shorter than min_len."""
    merged = []
    for s, e in sorted(intervals):
        if merged and s - merged[-1][1] < merge_gap:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= min_len]


def _weave_mask(ay: np.ndarray, v: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    """Seconds inside a window with repeated lateral sign reversals (weaving)."""
    h = cfg.weave_hysteresis_mps2
    state, crossings = 0, np.zeros(len(ay))
    for i, a in enumerate(ay):
        new = 1 if a > h else (-1 if a < -h else state)
        if state != 0 and new != state:
            crossings[i] = 1
        state = new
    count = pd.Series(crossings).rolling(cfg.weave_window_s, center=True, min_periods=1).sum().to_numpy()
    return (count >= cfg.weave_min_crossings) & (v > 5)


def detect_events(df: pd.DataFrame, cfg: DetectionConfig = DetectionConfig(),
                  use_debounce: bool = True) -> pd.DataFrame:
    """Detect events. `df` must come from signals.add_derived (needs ax_s, ay_s, speed_s...).

    With use_debounce=False the raw (unsmoothed) accelerations are thresholded sample
    by sample: this is the ablation baseline used in the README.
    """
    ax = df["ax_s"].to_numpy() if use_debounce else df["ax"].to_numpy()
    ay = df["ay_s"].to_numpy() if use_debounce else df["ay"].to_numpy()
    spd = df["speed_s"].to_numpy()
    lim = df["speed_limit_kmh"].to_numpy()
    ts = df["ts"].to_numpy()
    min_len = cfg.min_duration_s if use_debounce else 1
    gap = cfg.merge_gap_s if use_debounce else 1
    found = []

    def add(etype, intervals, value_arr, agg):
        for s, e in intervals:
            seg = value_arr[s:e]
            found.append({"type": etype, "start_ts": int(ts[s]), "end_ts": int(ts[e - 1]) + 1,
                          "duration_s": int(ts[e - 1] - ts[s] + 1), "peak": float(agg(seg)),
                          "speed_kmh": float(spd[s]), "road_type": df["road_type"].iloc[s]
                          if "road_type" in df else None})

    add("harsh_brake", debounce(runs(ax <= cfg.harsh_brake_mps2), min_len, gap), ax, np.min)
    add("harsh_accel", debounce(runs(ax >= cfg.harsh_accel_mps2), min_len, gap), ax, np.max)
    add("harsh_corner", debounce(runs(np.abs(ay) >= cfg.harsh_corner_mps2), min_len, gap),
        np.abs(ay), np.max)
    add("speeding", debounce(runs(spd > lim * cfg.speeding_ratio), cfg.speeding_min_s, 5),
        spd - lim, np.max)
    engine = df["engine_on"].to_numpy() if "engine_on" in df else np.ones(len(df))
    add("idling", debounce(runs((spd < cfg.idle_speed_kmh) & (engine > 0)), cfg.idle_min_s, 5),
        spd, np.mean)
    weave = _weave_mask(df["ay_s"].to_numpy(), df["v_mps"].to_numpy(), cfg)
    add("erratic", debounce(runs(weave), cfg.erratic_min_s, 10), df["ay_s"].to_numpy(), np.std)
    cols = ["type", "start_ts", "end_ts", "duration_s", "peak", "speed_kmh", "road_type"]
    return pd.DataFrame(found, columns=cols).sort_values("start_ts").reset_index(drop=True)
