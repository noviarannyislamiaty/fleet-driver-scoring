"""Interval matching of detected events against injected ground truth."""
from __future__ import annotations

import pandas as pd


def match_events(detected: pd.DataFrame, truth: pd.DataFrame, tolerance_s: int = 2) -> dict:
    """Greedy one-to-one matching per (trip_id, type) by interval overlap (+/- tolerance).

    Both frames need columns trip_id, type, start_ts, end_ts. Returns per-type
    tp/fp/fn/precision/recall/f1.
    """
    types = sorted(set(detected.get("type", pd.Series(dtype=str))) | set(truth.get("type", pd.Series(dtype=str))))
    detected = detected.reset_index(drop=True)
    truth = truth.reset_index(drop=True)
    out = {}
    for t in types:
        d = detected[detected.type == t] if len(detected) else detected
        g = truth[truth.type == t] if len(truth) else truth
        tp = 0
        used = set()
        d_groups = {k: v for k, v in d.groupby("trip_id")} if len(d) else {}
        for trip, gg in (g.groupby("trip_id") if len(g) else []):
            dd = d_groups.get(trip)
            if dd is None:
                continue
            for _, ge in gg.iterrows():
                for idx, de in dd.iterrows():
                    if idx in used:
                        continue
                    if de.start_ts <= ge.end_ts + tolerance_s and de.end_ts >= ge.start_ts - tolerance_s:
                        used.add(idx)
                        tp += 1
                        break
        fp = len(d) - len(used)
        fn = len(g) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[t] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3),
                  "recall": round(r, 3), "f1": round(f1, 3), "n_truth": len(g)}
    return out
