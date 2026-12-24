"""End-to-end demo pipeline: simulate -> segment -> detect -> evaluate -> score -> report."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import anomaly, charts, reports
from .config import DetectionConfig, FuelConfig
from .evaluation import match_events
from .events import detect_events
from .fuel import idle_costs
from .scoring import fit_fleet_model, score_drivers, shrink
from .segmentation import detect_stops, segment_trips, segmentation_accuracy
from .signals import add_derived, resample_1hz
from .simulator import make_fleet, simulate_fleet
from .trip import process_fleet

RISK = reports.RISK_TYPES


def week_of(ts: pd.Series) -> pd.Series:
    d = pd.to_datetime(ts, unit="s", utc=True)
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")


def shrinkage_holdout(trips, events, model, n_small: int = 3, min_trips: int = 10) -> dict:
    """Score each driver from only their first `n_small` trips (a 'new / part-time driver'
    view), and compare raw vs EB ratio against the ratio measured on their other trips."""
    ev = events.assign(w=events.type.map(model.weights).fillna(0.0))
    obs = ev.groupby("trip_id").w.sum()
    t = trips.copy()
    t["obs"] = t.trip_id.map(obs).fillna(0.0)
    t["exp"] = sum(t[f"km_{r}"] * model.rate_per_km[r] for r in model.rate_per_km)
    rows = []
    for drv, g in t.sort_values("start_ts").groupby("driver_id"):
        if len(g) < min_trips:
            continue
        small, rest = g.iloc[:n_small], g.iloc[n_small:]
        ref = rest.obs.sum() / rest.exp.sum()
        raw = small.obs.sum() / small.exp.sum()
        eb = float(shrink([small.obs.sum()], [small.exp.sum()], model)[0])
        rows.append((drv, raw, eb, ref))
    r = pd.DataFrame(rows, columns=["driver_id", "raw", "eb", "ref"])
    return {"n_drivers": len(r), "n_small_trips": n_small,
            "mae_raw": round(float((r.raw - r.ref).abs().mean()), 3),
            "mae_eb": round(float((r.eb - r.ref).abs().mean()), 3)}


def run_demo(out_dir="outputs", data_dir="data", docs_dir="docs", n_drivers=40, weeks=4,
             seed=7, verbose=True) -> dict:
    t_start = time.time()
    out, data, docs = Path(out_dir), Path(data_dir), Path(docs_dir)
    for p in (out, data / "sample", docs, out / "coaching"):
        p.mkdir(parents=True, exist_ok=True)
    cfg, fuel = DetectionConfig(), FuelConfig()

    def log(msg):
        if verbose:
            print(f"[{time.time() - t_start:6.1f}s] {msg}", flush=True)

    fleet = make_fleet(n_drivers, seed=seed)
    pings, gt, truth = simulate_fleet(fleet, weeks=weeks, seed=seed + 4)
    log(f"simulated {len(pings):,} pings, {len(truth)} trips, {len(gt)} ground-truth events")

    # --- trip segmentation from the raw stream (simulator trip ids are NOT used) ---
    seg = segment_trips(pings.drop(columns=[]), gap_s=cfg.trip_gap_s)
    seg_acc = segmentation_accuracy(seg)
    seg_map = seg.groupby("seg_trip_id")["trip_id"].agg(lambda s: s.mode().iloc[0])
    log(f"segmentation: {seg_acc}")

    trips, events = process_fleet(seg.drop(columns=["trip_id"]), trip_col="seg_trip_id", cfg=cfg, fuel=fuel)
    trips["true_trip_id"] = trips.trip_id.map(seg_map)
    events["true_trip_id"] = events.trip_id.map(seg_map)
    trips = trips.merge(truth[["trip_id", "anomalous"]].rename(columns={"trip_id": "true_trip_id"}),
                        on="true_trip_id", how="left")
    log(f"processed {len(trips)} trips, {len(events)} detected events")

    # --- detection QA vs ground truth (+ ablation without filter/debounce) ---
    det_eval = events.rename(columns={"trip_id": "seg_id", "true_trip_id": "trip_id"})
    metrics = match_events(det_eval, gt)
    raw_ev = []
    for tid, g in pings.groupby("trip_id", sort=False):
        d = add_derived(resample_1hz(g), cfg.smooth_window_s)
        raw_ev.append(detect_events(d, cfg, use_debounce=False).assign(trip_id=tid))
    metrics_raw = match_events(pd.concat(raw_ev, ignore_index=True), gt)
    log("detection evaluated")

    # --- stops inside trips (sample statistic) ---
    n_stops = 0
    for tid, g in seg.groupby("seg_trip_id", sort=False):
        n_stops += len(detect_stops(g.sort_values("ts"), cfg.idle_speed_kmh, cfg.stop_min_s))

    # --- scoring ---
    trips["week"] = week_of(trips.start_ts)
    events["week"] = week_of(events.start_ts)
    model = fit_fleet_model(trips, events)
    drv = score_drivers(trips, events, model)
    weekly = score_drivers(trips, events, model, keys=("driver_id", "week"))
    weekly["trips"] = weekly.set_index(["driver_id", "week"]).index.map(
        trips.groupby(["driver_id", "week"]).size()).values
    weekly["rank"] = weekly.groupby("week").score.rank(ascending=False, method="min").astype(int)
    for t in RISK:
        c = events[events.type == t].groupby(["driver_id", "week"]).size()
        weekly[f"{t}_per_100km"] = (weekly.set_index(["driver_id", "week"]).index.map(c).fillna(0).values
                                    / weekly.km.clip(lower=1e-6) * 100)
    prof = pd.DataFrame([f.to_dict() for f in fleet])
    rho_eb = spearmanr(drv.merge(prof, on="driver_id")[["score", "risk"]])[0]
    holdout = shrinkage_holdout(trips, events, model)
    log(f"scoring: alpha={model.alpha:.2f}, spearman(score, latent risk)={rho_eb:.3f}, holdout={holdout}")

    # --- fuel / idling ---
    costs = idle_costs(trips, fuel)
    costs_w = idle_costs(trips, fuel, keys=("driver_id", "week"))
    weekly_avoidable = costs.avoidable_cost.sum() / weeks

    # --- anomaly model ---
    scores, flags, _ = anomaly.fit_flag(trips, contamination=0.03, seed=0)
    trips["anomaly_score"], trips["anomaly_flag"] = scores, flags
    an = anomaly.evaluate(scores, trips.anomalous.fillna(False), flags)
    base = anomaly.trip_features(trips)["harsh_per_100km"]
    an["baseline_harsh_rate_roc_auc"] = anomaly.evaluate(base, trips.anomalous.fillna(False))["roc_auc"]
    log(f"anomaly: {an}")

    # --- leaderboard ---
    agg = trips.groupby("driver_id").agg(trips=("trip_id", "size"),
                                         driving_h=("moving_s", lambda s: s.sum() / 3600),
                                         anomalous_trips_flagged=("anomaly_flag", "sum"))
    cnt = events.pivot_table(index="driver_id", columns="type", values="start_ts", aggfunc="size",
                             fill_value=0)
    last_weeks = sorted(weekly.week.unique())
    trend = weekly.pivot(index="driver_id", columns="week", values="score")
    lb = (drv.merge(agg, on="driver_id").merge(cnt, on="driver_id", how="left")
          .merge(costs[["driver_id", "idle_h", "avoidable_idle_h", "avoidable_cost"]], on="driver_id"))
    if len(last_weeks) >= 2:
        lb["trend_last_vs_first_week"] = lb.driver_id.map(trend[last_weeks[-1]] - trend[last_weeks[0]])
    lb = lb.sort_values("score", ascending=False).reset_index(drop=True)
    lb.insert(0, "rank", np.arange(1, len(lb) + 1))
    lb = lb.round(3)
    det_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "event_type"})
    det_df["precision_raw_threshold"] = det_df.event_type.map({k: v["precision"] for k, v in metrics_raw.items()})
    summary = {
        "fleet": "Lintas Kilat Logistics (fictional)", "drivers": n_drivers, "weeks": weeks,
        "trips": len(trips), "pings": len(pings), "total_km": round(float(trips.distance_km.sum()), 1),
        "median_score": round(float(drv.score.median()), 1),
        "weekly_avoidable_idle_cost": round(float(weekly_avoidable), 2),
        "annualised_avoidable_idle_cost": round(float(weekly_avoidable * 52), 2),
        "annualised_avoidable_idle_co2_kg": round(float(costs.avoidable_co2_kg.sum() / weeks * 52), 1),
        "eb_alpha": round(model.alpha, 3),
    }
    reports.write_leaderboard_xlsx(out / "fleet_leaderboard.xlsx", lb, det_df, summary)

    # --- coaching reports for the latest week ---
    wk = last_weeks[-1]
    fleet_week = weekly[weekly.week == wk]
    n_reports = 0
    for d_id in sorted(fleet_week.driver_id):
        r = reports.build_coaching(d_id, weekly, events, costs_w, fleet_week, wk)
        (out / "coaching" / f"{d_id}_{wk}.md").write_text(reports.render_markdown(r))
        (out / "coaching" / f"{d_id}_{wk}.html").write_text(reports.render_html(r))
        n_reports += 1

    # --- charts: pick the busiest trip of the lowest-scoring driver ---
    worst = lb.driver_id.iloc[-1]
    cand = trips[trips.driver_id == worst].copy()
    cand["n_risk"] = cand[[f"n_{t}" for t in RISK]].sum(axis=1)
    cand = cand[cand.duration_s <= 1500]
    pick = cand.sort_values("n_risk", ascending=False).iloc[0] if len(cand) else trips.iloc[0]
    tp = seg[seg.seg_trip_id == pick.trip_id].drop(columns=["seg_trip_id"])
    d = add_derived(resample_1hz(tp), cfg.smooth_window_s)
    ev_trip = events[events.trip_id == pick.trip_id]
    gt_trip = gt[(gt.trip_id == pick.true_trip_id) & (gt.type != "idling")]
    charts.plot_trip_trace(d, ev_trip, gt_trip, docs / "trip_trace.png",
                           f"Trip {pick.true_trip_id}: detected events vs injected ground truth")
    low_km = float(drv.km.quantile(0.2))
    charts.plot_leaderboard(lb, docs / "leaderboard.png", low_km)
    charts.plot_detection(metrics, metrics_raw, docs / "detection_quality.png")
    tp.to_csv(data / "sample" / "sample_trip.csv", index=False)

    # --- data exports (modest size) ---
    one_day = pings[pings.trip_id.str.startswith(f"{fleet[0].driver_id}-W1D")]
    first_day = one_day.trip_id.str.extract(r"(W1D\d)")[0].iloc[0]
    one_day[one_day.trip_id.str.contains(first_day)].to_csv(data / "sample" / "sample_day_stream.csv", index=False)
    prof.round(4).to_csv(data / "drivers_ground_truth.csv", index=False)
    gt.to_csv(data / "events_ground_truth.csv", index=False)
    truth.to_csv(data / "trips_ground_truth.csv", index=False)
    trips.round(4).to_csv(out / "trips_scored.csv", index=False)
    events.round(3).to_csv(out / "events_detected.csv", index=False)
    weekly.round(3).to_csv(out / "weekly_scores.csv", index=False)
    (data / "fleet_model.json").write_text(json.dumps(model.to_dict(), indent=2))

    result = {
        "summary": summary, "segmentation": seg_acc, "stops_detected": n_stops,
        "detection": metrics, "detection_raw_threshold": metrics_raw,
        "scoring": {"spearman_score_vs_latent_risk": round(float(rho_eb), 3), "holdout": holdout,
                    "alpha": round(model.alpha, 3), "phi": round(model.phi, 3),
                    "rate_per_km": {k: round(v, 4) for k, v in model.rate_per_km.items()},
                    "score_min": round(float(drv.score.min()), 1),
                    "score_max": round(float(drv.score.max()), 1)},
        "anomaly": an, "coaching_reports": n_reports, "report_week": wk,
        "chart_trip": pick.true_trip_id, "runtime_s": round(time.time() - t_start, 1),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    log(f"done: {n_reports} coaching reports, outputs in {out}/")
    return result
