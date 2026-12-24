"""Shared single-trip scoring used by the CLI and the API."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from .config import FuelConfig
from .scoring import FleetModel, score_trip
from .segmentation import detect_stops
from .trip import process_trip

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATHS = [PKG_DIR.parent / "data" / "fleet_model.json", PKG_DIR / "default_model.json"]


def load_model(path: str | os.PathLike | None = None) -> FleetModel:
    candidates = [Path(path)] if path else []
    env = os.environ.get("FLEETSCORE_MODEL")
    if env:
        candidates.append(Path(env))
    candidates += DEFAULT_MODEL_PATHS
    for c in candidates:
        if c.exists():
            return FleetModel.from_dict(json.loads(c.read_text()))
    raise FileNotFoundError("no fleet model found; run `python -m fleetscore.cli demo` first")


def score_trip_frame(pings: pd.DataFrame, model: FleetModel, fuel: FuelConfig = FuelConfig()) -> dict:
    d, ev, summary = process_trip(pings)
    result = score_trip(summary, ev, model)
    idle_l = summary["excess_idle_s"] / 3600 * fuel.idle_l_per_h
    stops = detect_stops(d, 2.0, 30)
    return {
        "summary": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()},
        "score": result,
        "avoidable_idle_cost": round(idle_l * fuel.fuel_price_per_l, 2),
        "n_stops": int(len(stops)),
        "events": ev.round(3).to_dict("records"),
    }
