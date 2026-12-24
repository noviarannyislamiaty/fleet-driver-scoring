"""Exposure-adjusted, empirical-Bayes-shrunk driver safety scores.

Score logic
-----------
1. Each risk event gets a weight (ScoringConfig.weights) -> penalty points.
2. Fleet penalty rate per km is estimated *per road type* (urban driving naturally
   produces more braking), so each driver's *expected* penalty is
   E_i = sum_r km_ir * rate_r  (indirect standardisation, like an SMR).
3. Raw ratio SMR_i = O_i / E_i. Low-mileage drivers have noisy ratios, so we use a
   Gamma-Poisson empirical-Bayes posterior mean
   SMR_i^EB = (alpha + O_i/phi) / (alpha + E_i/phi)
   where phi is a quasi-Poisson dispersion factor for weighted counts and alpha is
   fitted by method of moments across drivers.
4. Score = clip(base - points_per_doubling * log2(SMR^EB), 0, 100).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .config import ScoringConfig

ROADS = ("urban", "arterial", "highway", "unknown")


@dataclass
class FleetModel:
    rate_per_km: dict      # penalty points per km by road type
    alpha: float           # Gamma prior shape (prior mean 1)
    phi: float             # dispersion of weighted penalty counts
    base_score: float
    points_per_doubling: float
    weights: dict

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def penalties(events: pd.DataFrame, cfg: ScoringConfig = ScoringConfig()) -> pd.Series:
    if events is None or len(events) == 0:
        return pd.Series(dtype=float)
    return events["type"].map(cfg.weights).fillna(0.0)


def fit_fleet_model(trips: pd.DataFrame, events: pd.DataFrame,
                    cfg: ScoringConfig = ScoringConfig()) -> FleetModel:
    ev = events.copy()
    ev["w"] = penalties(ev, cfg)
    ev = ev[ev.w > 0]
    ev["road_type"] = ev["road_type"].fillna("unknown")
    rates = {}
    for r in ROADS:
        km = float(trips.get(f"km_{r}", pd.Series(0.0)).sum())
        pts = float(ev.loc[ev.road_type == r, "w"].sum())
        rates[r] = pts / km if km > 0 else 0.0
    total_km = float(sum(trips.get(f"km_{r}", pd.Series(0.0)).sum() for r in ROADS))
    overall = float(ev.w.sum()) / total_km if total_km else 0.0
    for r in ROADS:  # roads with no exposure fall back to the overall rate
        if rates[r] == 0.0:
            rates[r] = overall
    phi = float((ev.w ** 2).sum() / ev.w.sum()) if len(ev) else 1.0
    model = FleetModel(rates, 1.0, phi, cfg.base_score, cfg.points_per_doubling, dict(cfg.weights))
    by = _observed_expected(trips, ev, model, ["driver_id"])
    by = by[by.expected > 0]
    smr = by.observed / by.expected
    var_theta = float(smr.var(ddof=1) - (phi / by.expected).mean()) if len(by) > 2 else 0.0
    model.alpha = float(1.0 / var_theta) if var_theta > 1e-3 else 1000.0
    return model


def _observed_expected(trips, ev_weighted, model: FleetModel, keys):
    t = trips.copy()
    t["expected"] = sum(t.get(f"km_{r}", 0.0) * model.rate_per_km[r] for r in ROADS)
    t["km"] = sum(t.get(f"km_{r}", 0.0) for r in ROADS)
    obs = ev_weighted.groupby("trip_id")["w"].sum()
    t["observed"] = t["trip_id"].map(obs).fillna(0.0)
    return t.groupby(keys)[["observed", "expected", "km"]].sum().reset_index()


def score_from_smr(smr: float, model: FleetModel) -> float:
    smr = max(smr, 1e-6)
    return float(np.clip(model.base_score - model.points_per_doubling * math.log2(smr), 0, 100))


def shrink(observed, expected, model: FleetModel):
    o = np.asarray(observed, dtype=float) / model.phi
    e = np.asarray(expected, dtype=float) / model.phi
    return (model.alpha + o) / (model.alpha + e)


def score_drivers(trips: pd.DataFrame, events: pd.DataFrame, model: FleetModel,
                  keys=("driver_id",)) -> pd.DataFrame:
    ev = events.copy()
    ev["w"] = ev["type"].map(model.weights).fillna(0.0)
    ev = ev[ev.w > 0]
    by = _observed_expected(trips, ev, model, list(keys))
    by["smr_raw"] = np.where(by.expected > 0, by.observed / by.expected.where(by.expected > 0, 1), np.nan)
    by["smr_eb"] = shrink(by.observed, by.expected, model)
    by["score"] = [score_from_smr(s, model) for s in by.smr_eb]
    by["score_unshrunk"] = [score_from_smr(s, model) if not np.isnan(s) else np.nan
                            for s in by.smr_raw.fillna(np.nan)]
    by["penalty_per_100km"] = np.where(by.km > 0, by.observed / by.km.where(by.km > 0, 1) * 100, 0.0)
    return by


def score_trip(summary: dict, events: pd.DataFrame, model: FleetModel) -> dict:
    w = events["type"].map(model.weights).fillna(0.0).sum() if len(events) else 0.0
    expected = sum(summary.get(f"km_{r}", 0.0) * model.rate_per_km[r] for r in ROADS)
    smr_eb = float(shrink([w], [expected], model)[0])
    return {"penalty_points": float(w), "expected_points": float(expected),
            "smr_eb": smr_eb, "trip_score": round(score_from_smr(smr_eb, model), 1)}
