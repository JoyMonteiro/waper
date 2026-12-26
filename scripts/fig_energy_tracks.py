"""Energy tracks over ridges and troughs, 35-60N: longitude against time.

RULE is "none", or a rule of ``energy_links.py`` whose links are to be drawn (they failed their test).

    PYTHONPATH=.:scripts python scripts/fig_energy_tracks.py OUTDIR [RULE] [MONTH] [FIRST DAY] [LAST DAY]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from energy_links import REPO
from matplotlib.lines import Line2D

from waper.io.fields import load_v

HANDOVER, BRANCH = "#8a3ffc", "#1b7f5c"


def line(ax, lon, time, **style) -> None:
    """A line that leaves the map on one side and returns on the other."""
    x = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(lon, float))))
    for turn in (-360, 0, 360):
        ax.plot(x - 360 * np.floor(x[0] / 360) + turn, time, clip_on=True, **style)


def main(out: Path, rule: str = "none", month: int = 10, first: int = 9, last: int = 23) -> None:
    p = pd.read_pickle(out / f"era5_{month:02d}.pkl")
    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_2024{month:02d}.nc", start=f"2024-{month:02d}-{first:02d}T00",
               end=f"2024-{month:02d}-{last:02d}T18", coarsen=None).isel(time=slice(None, None, 6))
    belt = v.sel(latitude=slice(60, 35))
    belt = belt.weighted(np.cos(np.deg2rad(belt.latitude))).mean("latitude").load()
    fig, ax = plt.subplots(figsize=(7.2, 10.4), dpi=150)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.87, bottom=0.17)
    ax.contourf(belt.longitude, belt.time, belt, levels=np.arange(-32, 33, 4), cmap="RdBu_r", extend="both", alpha=0.75)
    steps, life = p["steps"], p["life"]
    for _, t in steps[steps.track_id.isin(life.index[(life["max"] - life["min"]) >= 4])].groupby("track_id"):
        t = t[t.lat.between(35, 60)]
        for _, piece in t.groupby((t.k.diff() > 3).cumsum()):  # not across a stretch outside the belt
            line(ax, piece.lon, piece.time, color="black", lw=2.6, solid_capstyle="round")
    times, counts = pd.DatetimeIndex(p["times"]), {"handover": 0, "branch": 0}
    for b in p["births"].to_dict("records") if rule != "none" else ():
        if b[f"{rule} share"] < 0.5 or not b[rule]:
            continue
        a = steps[(steps.track_id == b[rule]) & (steps.k <= b["k"])]
        if a.empty:
            continue
        a = a.iloc[-1] if a.k.iloc[-1] < b["k"] - 4 else a[a.k >= b["k"] - 4].iloc[0]
        kind = "handover" if life["max"].get(b[rule], 10**6) <= b["k"] + 8 else "branch"
        counts[kind] += pd.Timestamp(year=2024, month=month, day=first) <= times[b["k"]] < pd.Timestamp(year=2024, month=month, day=last) + pd.Timedelta("1D")
        line(ax, [a.lon, b["lon"]], [a.time, times[b["k"]]], color=HANDOVER if kind == "handover" else BRANCH, lw=3.4, ls=(0, (1.6, 1)))
        ax.plot(b["lon"] % 360, times[b["k"]], "o", ms=8, color=HANDOVER if kind == "handover" else BRANCH, mec="white", mew=1.2)
    ax.set(xlim=(0, 360), ylim=(belt.time.values[-1], belt.time.values[0]), xticks=range(0, 361, 90))
    ax.set_xticklabels(["0°", "90°E", "180°", "90°W", "0°"], fontsize=14)
    ax.yaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.tick_params(axis="y", labelsize=14)
    top = pd.Timestamp(belt.time.values[-1]) - pd.Timedelta("6h")
    slope = 3.6 * 48 / (111.195 * np.cos(np.deg2rad(47.5)))
    for start, speed, colour in ((8, 7, BRANCH), (8, 22, HANDOVER)):
        ax.plot([start, start + speed * slope], [top - pd.Timedelta("48h"), top], color=colour, lw=5, solid_capstyle="round")
    handles = [Line2D([], [], color="black", lw=2.6, label="energy peak, tracked"),
               Line2D([], [], color=BRANCH, lw=5, label="slope of 7 m/s: ridges and troughs"),
               Line2D([], [], color=HANDOVER, lw=5, label="slope of 22 m/s: energy reaching the next patch")]
    if rule != "none":
        handles += [Line2D([], [], color=c, lw=3.4, ls=(0, (1.6, 1)), marker="o", label=n)
                    for c, n in ((HANDOVER, "handover (old one ends)"), (BRANCH, "branch (old one lives on)"))]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, -0.05), fontsize=13, frameon=False)
    fig.text(0.03, 0.955, "Energy tracks over ridges and troughs", fontsize=18, weight="bold")
    fig.text(0.03, 0.895, f"{first}–{last} {v.time.dt.strftime('%B').values[0]} 2024. Time runs downward.\n"
             "Colours: north–south wind, 35–60°N (red: northward).", fontsize=13)
    fig.savefig(out / f"tracks_{month:02d}.png")
    print(counts)


if __name__ == "__main__":
    folder, *rest = sys.argv[1:]
    main(Path(folder), *rest[:1], *map(int, rest[1:]))
