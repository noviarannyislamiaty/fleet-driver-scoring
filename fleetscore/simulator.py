"""Synthetic 1 Hz telematics simulator with ground-truth event labels.

Everything here is invented: fictional fleet "Lintas Kilat Logistics (fictional)",
pseudonymous drivers DRV-001..., vans VAN-001.... No real people or companies.

A trip is built second by second from a route plan (road segments with speed
limits), a first-order speed controller, and injected behaviours:
harsh braking / acceleration / cornering, speeding episodes, long engine-on
idles and phone-use-like erratic (weaving) segments. Sensor noise, GPS dropouts
and single-sample pothole spikes are added so detection is not trivial.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

ROAD_LIMITS_KMH = {"urban": 50, "arterial": 70, "highway": 100}
# how strongly each road type provokes harsh longitudinal/lateral events
ROAD_EVENT_MULT = {"urban": 1.6, "arterial": 1.0, "highway": 0.5}
BASE_RATE_PER_H = {  # injected events per driving hour for a risk=1 driver on arterial
    "harsh_brake": 1.4, "harsh_accel": 1.1, "harsh_corner": 0.8,
    "speeding": 0.9, "erratic": 0.25,
}
PING_COLUMNS = ["vehicle_id", "driver_id", "trip_id", "ts", "lat", "lon", "speed_kmh",
                "ax", "ay", "engine_on", "road_type", "speed_limit_kmh"]
DEPOT = (0.9150, 104.4600)  # fictional depot coordinates (no real address implied)
EPOCH = 1795392000  # 2026-11-23 00:00 UTC, a Monday


@dataclass
class DriverProfile:
    driver_id: str
    vehicle_id: str
    risk: float            # latent harsh-event multiplier (1 = typical)
    speed_risk: float      # latent speeding multiplier
    phone_risk: float      # latent erratic-segment multiplier
    idle_habit: float      # probability a delivery stop is a long engine-on idle
    urban_share: float     # share of route time in urban roads
    trips_per_day: int
    days_per_week: int
    weekly_trend: float    # multiplicative risk change per week (coaching effect)

    def to_dict(self):
        return asdict(self)


def make_fleet(n_drivers: int = 40, seed: int = 7) -> list[DriverProfile]:
    rng = np.random.default_rng(seed)
    fleet = []
    for i in range(n_drivers):
        part_time = rng.random() < 0.2  # low-mileage drivers -> shrinkage matters
        fleet.append(DriverProfile(
            driver_id=f"DRV-{i + 1:03d}",
            vehicle_id=f"VAN-{i + 1:03d}",
            risk=float(np.exp(rng.normal(0.0, 0.55))),
            speed_risk=float(np.exp(rng.normal(0.0, 0.6))),
            phone_risk=float(np.exp(rng.normal(-0.2, 0.8))),
            idle_habit=float(rng.beta(2, 5)),
            urban_share=float(rng.uniform(0.25, 0.8)),
            trips_per_day=int(rng.integers(1, 3) if part_time else rng.integers(3, 6)),
            days_per_week=int(rng.integers(1, 3) if part_time else 5),
            weekly_trend=float(rng.choice([1.0, 1.0, 0.85, 1.12])),
        ))
    return fleet


def _route_plan(rng, duration_s: int, urban_share: float):
    """Return per-second road type array built from contiguous segments."""
    roads = []
    while len(roads) < duration_s:
        r = rng.random()
        if r < urban_share:
            road, seg = "urban", int(rng.integers(120, 400))
        elif r < urban_share + (1 - urban_share) * 0.55:
            road, seg = "arterial", int(rng.integers(180, 500))
        else:
            road, seg = "highway", int(rng.integers(240, 700))
        roads.extend([road] * seg)
    return np.array(roads[:duration_s], dtype=object)


def _segments(roads):
    """(start, end_exclusive, road) contiguous runs."""
    out, start = [], 0
    for i in range(1, len(roads) + 1):
        if i == len(roads) or roads[i] != roads[start]:
            out.append((start, i, roads[start]))
            start = i
    return out


def simulate_trip(rng: np.random.Generator, profile: DriverProfile, trip_id: str,
                  start_ts: int, risk_mult: float = 1.0, anomalous: bool = False,
                  duration_s: int | None = None):
    """Simulate one trip. Returns (pings DataFrame, list of ground-truth event dicts)."""
    D = int(duration_s or rng.integers(600, 1800))
    roads = _route_plan(rng, D, profile.urban_share)
    limit = np.array([ROAD_LIMITS_KMH[r] for r in roads], dtype=float) / 3.6  # m/s
    target = limit * rng.uniform(0.85, 0.97)
    busy = np.zeros(D, dtype=bool)          # seconds already used by an injection
    busy[:40] = True
    busy[-40:] = True
    target[:int(rng.integers(5, 25))] = 0.0  # warm-up at depot
    target[-15:] = 0.0                        # park at the end
    risk = profile.risk * risk_mult
    speed_risk = profile.speed_risk * risk_mult
    phone = profile.phone_risk
    if anomalous:  # unauthorised-use-like trip: extreme speeding & aggression
        risk, speed_risk, phone = risk * 4.0, speed_risk * 5.0, phone * 3.0
    gt = []

    def free_window(lo, hi, length):
        for _ in range(30):
            if hi - lo - length <= 0:
                return None
            s = int(rng.integers(lo, hi - length))
            if not busy[max(0, s - 8):s + length + 8].any():
                return s
        return None

    # --- traffic stops & long idles (deliveries) in urban/arterial segments ---
    idle_windows = []
    for s0, s1, road in _segments(roads):
        if road == "highway":
            continue
        t = s0 + int(rng.integers(60, 180))
        while t < s1 - 60:
            if not busy[t - 15:t + 60].any():
                if rng.random() < profile.idle_habit * 0.35:
                    dwell = int(rng.integers(150, 420))
                    kind = "idle"
                else:
                    dwell = int(rng.integers(12, 45))
                    kind = "stop"
                end = min(t + 12 + dwell, D - 41)
                if end > t + 20:
                    target[t:end] = 0.0
                    busy[t - 15:end + 15] = True
                    if kind == "idle":
                        idle_windows.append((t, end))
            t += int(rng.integers(90, 240))

    hours = D / 3600.0

    def n_events(etype, road_mult=1.0, r=1.0):
        lam = BASE_RATE_PER_H[etype] * r * road_mult * hours
        return int(rng.poisson(lam))

    # --- speeding episodes (arterial/highway only) ---
    for s0, s1, road in _segments(roads):
        if road == "urban" or s1 - s0 < 120:
            continue
        lam = BASE_RATE_PER_H["speeding"] * speed_risk * (s1 - s0) / 3600.0
        for _ in range(int(rng.poisson(lam))):
            length = int(rng.integers(40, 110))
            s = free_window(s0 + 10, s1 - 10, length)
            if s is None:
                continue
            target[s:s + length] = limit[s:s + length] * rng.uniform(1.22, 1.38)
            busy[s:s + length] = True
            gt.append({"type": "speeding", "start": s, "end": s + length})

    # --- erratic weaving segments ---
    erratic_windows = []
    for _ in range(n_events("erratic", 1.0, phone)):
        length = int(rng.integers(60, 150))
        s = free_window(40, D - 40, length)
        if s is None or limit[s] < 13:
            continue
        busy[s:s + length] = True
        erratic_windows.append((s, s + length, float(rng.uniform(5.0, 9.0))))
        gt.append({"type": "erratic", "start": s, "end": s + length})

    # --- harsh event schedule (applied inside the dynamics loop) ---
    road_mult = np.array([ROAD_EVENT_MULT[r] for r in roads])
    mean_mult = float(road_mult.mean())
    brake_at, accel_pending, corner_at = set(), 0, set()
    for _ in range(n_events("harsh_brake", mean_mult, risk)):
        s = free_window(40, D - 40, 6)
        if s is not None:
            brake_at.add(s)
            busy[s:s + 6] = True
    accel_pending = n_events("harsh_accel", mean_mult, risk)
    for _ in range(n_events("harsh_corner", mean_mult, risk)):
        s = free_window(40, D - 40, 5)
        if s is not None:
            corner_at.add(s)
            busy[s:s + 5] = True

    # --- dynamics loop ---
    acc_max = rng.uniform(1.0, 1.6)
    v = 0.0
    speed = np.zeros(D)
    ax_true = np.zeros(D)
    ay_true = np.zeros(D)
    override = 0
    override_a = 0.0
    corner_left = 0
    corner_a = 0.0
    turn_left = 0
    turn_a = 0.0
    erratic_map = np.zeros(D)
    erratic_period = np.zeros(D)
    for s, e, p in erratic_windows:
        erratic_map[s:e] = 1.0
        erratic_period[s:e] = p
    for t in range(D):
        tgt = target[t]
        if erratic_map[t]:
            tgt = target[t] * (1 + 0.12 * math.sin(2 * math.pi * t / (erratic_period[t] * 3)))
        if override == 0 and t in brake_at and v > 11:
            override, override_a = int(rng.integers(2, 5)), -rng.uniform(3.2, 5.5)
            gt.append({"type": "harsh_brake", "start": t, "end": t + override})
        elif (override == 0 and accel_pending > 0 and v < 3 and tgt > 8
              and not busy[t + 1:t + 5].any() and rng.random() < 0.7):
            override, override_a = int(rng.integers(2, 4)), rng.uniform(2.9, 4.3)
            accel_pending -= 1
            gt.append({"type": "harsh_accel", "start": t, "end": t + override})
        if override > 0:
            a = override_a
            override -= 1
        else:
            a = float(np.clip(0.45 * (tgt - v), -2.1, acc_max))
            if erratic_map[t]:
                a += rng.normal(0, 0.35)
        v_new = max(0.0, v + a)
        if v_new == 0.0 and override > 0:
            override = 0
        a_eff = v_new - v
        # lateral dynamics: ordinary turns, injected harsh corners, weaving
        if corner_left == 0 and t in corner_at and v > 6:
            corner_left = int(rng.integers(2, 4))
            corner_a = rng.choice([-1, 1]) * rng.uniform(3.7, 5.8)
            gt.append({"type": "harsh_corner", "start": t, "end": t + corner_left})
        if corner_left > 0:
            ay = corner_a
            corner_left -= 1
        else:
            if turn_left == 0 and v > 2 and rng.random() < (0.012 if roads[t] == "urban" else 0.004):
                turn_left = int(rng.integers(3, 7))
                turn_a = rng.choice([-1, 1]) * rng.uniform(0.8, 2.4)
            if turn_left > 0:
                ay = turn_a
                turn_left -= 1
            else:
                ay = 0.0
            if erratic_map[t] and v > 3:
                ay += 1.3 * math.sin(2 * math.pi * t / erratic_period[t])
        ax_true[t] = a_eff
        ay_true[t] = ay
        speed[t] = v_new
        v = v_new

    # ground-truth idle intervals: the stationary part of each long idle window
    for s, e in idle_windows:
        stationary = np.where(speed[s:e] < 0.05)[0]
        if len(stationary) >= 120:
            gt.append({"type": "idling", "start": s + int(stationary[0]), "end": s + int(stationary[-1]) + 1})

    # --- sensors ---
    ax = ax_true + rng.normal(0, 0.25, D)
    ay = ay_true + rng.normal(0, 0.25, D)
    n_spikes = int(rng.poisson(D / 600))
    for idx in rng.integers(40, D - 40, n_spikes):  # potholes: single-sample spikes
        ax[idx] -= rng.uniform(4.0, 7.0)
        ay[idx] += rng.choice([-1, 1]) * rng.uniform(3.0, 6.0)
    speed_kmh = speed * 3.6 + rng.normal(0, 0.8, D)
    speed_kmh = np.where(speed < 0.05, np.abs(rng.normal(0, 0.4, D)), speed_kmh).clip(0)
    # positions from integrated heading (yaw rate = ay / v)
    heading = float(rng.uniform(0, 2 * math.pi))
    x = y = 0.0
    lat = np.zeros(D)
    lon = np.zeros(D)
    for t in range(D):
        if speed[t] > 1:
            heading += ay_true[t] / speed[t] * 0.3
        x += speed[t] * math.cos(heading)
        y += speed[t] * math.sin(heading)
        lat[t] = DEPOT[0] + y / 111_320
        lon[t] = DEPOT[1] + x / (111_320 * math.cos(math.radians(DEPOT[0])))

    df = pd.DataFrame({
        "vehicle_id": profile.vehicle_id, "driver_id": profile.driver_id, "trip_id": trip_id,
        "ts": start_ts + np.arange(D), "lat": lat.round(6), "lon": lon.round(6),
        "speed_kmh": speed_kmh.round(2), "ax": ax.round(3), "ay": ay.round(3),
        "engine_on": 1, "road_type": roads, "speed_limit_kmh": (limit * 3.6).round(0).astype(int),
    })
    keep = rng.random(D) > 0.01  # 1 % GPS dropouts
    keep[[0, -1]] = True
    df = df[keep].reset_index(drop=True)
    events = [{"trip_id": trip_id, "driver_id": profile.driver_id, "type": g["type"],
               "start_ts": int(start_ts + g["start"]), "end_ts": int(start_ts + g["end"])}
              for g in gt]
    return df, events


def simulate_fleet(fleet: list[DriverProfile], weeks: int = 4, seed: int = 11,
                   anomaly_rate: float = 0.03):
    """Simulate `weeks` of operation. Returns (pings, gt_events, trips_truth)."""
    rng = np.random.default_rng(seed)
    pings, events, truth = [], [], []
    for prof in fleet:
        for w in range(weeks):
            risk_mult = prof.weekly_trend ** w
            days = sorted(rng.choice(5, size=prof.days_per_week, replace=False))
            for d in days:
                ts = EPOCH + (w * 7 + int(d)) * 86400 + 7 * 3600 + int(rng.integers(0, 1800))
                for k in range(prof.trips_per_day):
                    trip_id = f"{prof.driver_id}-W{w + 1}D{int(d) + 1}T{k + 1}"
                    anomalous = bool(rng.random() < anomaly_rate)
                    df, ev = simulate_trip(rng, prof, trip_id, ts, risk_mult, anomalous)
                    pings.append(df)
                    events.extend(ev)
                    truth.append({"trip_id": trip_id, "driver_id": prof.driver_id,
                                  "week": w + 1, "anomalous": anomalous,
                                  "start_ts": int(df.ts.iloc[0]), "end_ts": int(df.ts.iloc[-1])})
                    ts = int(df.ts.iloc[-1]) + int(rng.integers(600, 3600))  # parked, engine off
    return (pd.concat(pings, ignore_index=True), pd.DataFrame(events), pd.DataFrame(truth))
