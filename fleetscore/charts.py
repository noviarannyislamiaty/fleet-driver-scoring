"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"harsh_brake": "#257de0", "harsh_accel": "#f47230", "harsh_corner": "#00b894",
          "speeding": "#6a4ce2", "erratic": "#ee7fac", "idling": "#f2a600"}
MARKERS = {"harsh_brake": "v", "harsh_accel": "^", "harsh_corner": "D", "speeding": "s",
           "erratic": "X", "idling": "o"}
LABELS = {"harsh_brake": "Harsh brake", "harsh_accel": "Harsh accel", "harsh_corner": "Harsh corner",
          "speeding": "Speeding", "erratic": "Erratic", "idling": "Idle > 2 min"}


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def plot_trip_trace(d: pd.DataFrame, events: pd.DataFrame, truth: pd.DataFrame | None, path, title=""):
    t0 = d.ts.iloc[0]
    minutes = (d.ts - t0) / 60
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    if truth is not None and len(truth):
        for i, g in enumerate(truth.itertuples()):
            a1.axvspan((g.start_ts - t0) / 60, (g.end_ts - t0) / 60, color="#d9d9d9", alpha=0.6, lw=0,
                       label="Injected ground truth" if i == 0 else None)
    a1.plot(minutes, d.speed_limit_kmh, color=TEXT2, lw=1.2, ls="--", label="Speed limit")
    a1.plot(minutes, d.speed_s, color="#257de0", lw=1.6, label="Speed (smoothed GPS)")
    for t in COLORS:
        e = events[events.type == t]
        if len(e) == 0:
            continue
        x = (e.start_ts - t0) / 60
        y = np.interp(e.start_ts, d.ts, d.speed_s) + 6
        a1.scatter(x, y, marker=MARKERS[t], s=60, color=COLORS[t], edgecolor="white", linewidth=1.5,
                   zorder=5, label=f"{LABELS[t]} ({len(e)})")
    a1.set_ylabel("km/h", color=TEXT2)
    a1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
    a1.set_title(title, loc="left", color=TEXT, fontsize=12)
    _style(a1)
    a2.plot(minutes, d.ax, color="#cccccc", lw=0.6, label="Raw longitudinal accel")
    a2.plot(minutes, d.ax_s, color="#257de0", lw=1.4, label="Longitudinal (median-filtered)")
    a2.plot(minutes, d.ay_s, color="#00b894", lw=1.0, label="Lateral (median-filtered)")
    for y, lab in ((-3.0, "brake threshold"), (2.7, "accel threshold")):
        a2.axhline(y, color=TEXT2, lw=0.8, ls=":")
        a2.text(0, y + (0.25 if y > 0 else -0.25), lab, va="bottom" if y > 0 else "top",
                fontsize=8, color=TEXT2)
    a2.set_ylabel("m/s²", color=TEXT2)
    a2.set_xlabel("Minutes since trip start", color=TEXT2)
    a2.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
    _style(a2)
    fig.text(0.01, 0.005, "Synthetic data - fictional fleet", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_leaderboard(lb: pd.DataFrame, path, low_km: float):
    lb = lb.sort_values("score")
    fig, ax = plt.subplots(figsize=(9, 10))
    y = np.arange(len(lb))
    low = lb.km < low_km
    ax.barh(y[~low], lb.score[~low], color="#257de0", height=0.7, label="Safety score (EB-shrunk)")
    ax.barh(y[low], lb.score[low], color="#257de0", height=0.7, alpha=0.45, hatch="///",
            edgecolor="white", label=f"Low mileage (< {low_km:.0f} km)")
    ax.scatter(lb.score_unshrunk, y, marker="|", s=120, color=TEXT, zorder=5,
               label="Score without shrinkage")
    ax.set_yticks(y, lb.driver_id, fontsize=7.5)
    ax.set_xlim(0, 103)
    ax.set_xlabel("Safety score (0-100, higher is safer)", color=TEXT2)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("Fleet leaderboard, 4 weeks - shrinkage pulls low-mileage drivers toward the fleet",
                 loc="left", fontsize=11, color=TEXT)
    fig.text(0.01, 0.005, "Synthetic data - fictional fleet", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_detection(metrics: dict, metrics_raw: dict, path):
    types = [t for t in COLORS if t in metrics]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    x = np.arange(len(types))
    for ax, m, title in ((axes[0], metrics_raw, "Raw thresholding (no filter, no debounce)"),
                         (axes[1], metrics, "Median filter + debounce (shipped)")):
        p = [m[t]["precision"] for t in types]
        r = [m[t]["recall"] for t in types]
        ax.bar(x - 0.19, p, 0.36, color="#257de0", label="Precision")
        ax.bar(x + 0.19, r, 0.36, color="#f47230", label="Recall")
        for xi, v in zip(x - 0.19, p):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, [LABELS[t] for t in types], rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        _style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Evaluated against injected ground truth - synthetic data", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)
