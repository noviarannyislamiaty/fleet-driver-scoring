"""Idle fuel / cost / CO2 estimates."""
from __future__ import annotations

import pandas as pd

from .config import FuelConfig


def idle_costs(trips: pd.DataFrame, fuel: FuelConfig = FuelConfig(), keys=("driver_id",)) -> pd.DataFrame:
    g = trips.groupby(list(keys))[["idle_s", "excess_idle_s"]].sum().reset_index()
    g["idle_h"] = g.idle_s / 3600
    g["idle_l"] = g.idle_h * fuel.idle_l_per_h
    g["idle_cost"] = g.idle_l * fuel.fuel_price_per_l
    g["avoidable_idle_h"] = g.excess_idle_s / 3600
    g["avoidable_idle_l"] = g.avoidable_idle_h * fuel.idle_l_per_h
    g["avoidable_cost"] = g.avoidable_idle_l * fuel.fuel_price_per_l
    g["avoidable_co2_kg"] = g.avoidable_idle_l * fuel.co2_kg_per_l
    return g.drop(columns=["idle_s", "excess_idle_s"])
