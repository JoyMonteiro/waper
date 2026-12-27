"""Maps and band test for ``compare_fields_april.py``; run that first with the same OUTDIR.

    PYTHONPATH=.:scripts python scripts/fig_fields_april.py OUTDIR

band test : smoothed amplitude at the markers of each total-band packet when parts of the zonal
            spectrum are taken out of the total band (n 4-24, analytic signal in longitude)
tracks.png: the total-band packets, dark where the zonal field follows them, red where it does not
maps.png  : v with the smoothed amplitude of both fields, midway through the time without a partner
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from compare_fields_april import load
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from waper.tracking.packets.amplitude import _Globe, compute_rwp_envelope, smooth

WIND = LinearSegmentedColormap.from_list("wind", ["#2a78d6", "#f0efec", "#e34948"])
INK, MUTED, LOSS, KEEP = "#0b0b0b", "#52514e", "#e34948", "#2a78d6"
LEVELS = np.arange(14, 57, 6)
BANDS = {"all k": (0, 24), "k >= 3": (3, 24), "k <= 11": (0, 11), "k 3-11": (3, 11)}
SHOWN = (10, 19, 20, 18, 17, 12)  # lost, and cut short, south of 60N


def band(name: str):
    v, (low, high) = load(), BANDS[name]
    globe = _Globe.for_grid(v.latitude.values, v.longitude.values)
    sh = globe.transform(42)
    keep = (sh.l >= 4) & (sh.l <= 24) & (sh.m >= low) & (sh.m <= high)
    f = np.stack([globe.from_grid @ sh.synth(globe.analyse(x, 42) * keep) for x in v.values])
    return smooth(v.copy(data=compute_rwp_envelope(f, (0, 180))))


def unwrap(lon):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(lon, float))))


def tracks_figure(rows, table, path) -> None:
    fig, ax = plt.subplots(figsize=(15, 5.6), constrained_layout=True)
    for p in table.itertuples():
        g = rows[rows.track == p.track].sort_values("time")
        lon = unwrap(g.lon)
        for shift in (-360, 0, 360):
            ax.plot(lon + shift, g.lat, color="#c3c2b7", lw=1, zorder=1)
            for state, colour in (("followed", KEEP), ("other", LOSS)):
                m = (g.state == "followed").values == (state == "followed")
                ax.scatter(lon[m] + shift, g.lat[m], s=14, color=colour, lw=0, zorder=2)
            if 0 <= lon[0] + shift < 360:
                ax.annotate(f"{p.track}", (lon[0] + shift, g.lat.iloc[0]), xytext=(5, 5),
                            textcoords="offset points", fontsize=11, color=INK, weight="bold")
    ax.set(xlim=(0, 360), ylim=(18, 78), xlabel="longitude (°E)", ylabel="latitude (°N)",
           title="Total-band packets, 12–18 April 2011 (number at the start of each)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=t) for c, t in (
        (KEEP, "the zonal field has a marker for it"), (LOSS, "it does not"))],
        loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1, 1))
    fig.savefig(path, dpi=100)


def maps_figure(rows, tracks, v, path) -> None:
    fig, axes = plt.subplots(len(SHOWN), 2, figsize=(14, 3.1 * len(SHOWN)),
                             constrained_layout=True)
    for line, track in zip(axes, SHOWN, strict=True):
        g = rows[(rows.track == track) & (rows.state != "followed")].sort_values("time")
        at = g.iloc[len(g) // 2]
        x = (v.longitude.values - at.lon + 180) % 360 - 180
        order = np.argsort(x)
        for ax, (name, title) in zip(line, (("zonal", "zonal, k 3–11"),
                                            ("total", "total band, n 4–24")), strict=True):
            t = tracks[name]
            im = ax.pcolormesh(x[order], v.latitude, v.sel(time=at.time).values[:, order],
                               cmap=WIND, vmin=-50, vmax=50, shading="nearest", rasterized=True)
            c = ax.contour(x[order], v.latitude, t.amplitude.sel(time=at.time).values[:, order],
                           LEVELS, colors=INK, linewidths=1.1)
            ax.clabel(c, fontsize=7, fmt="%d")
            now = t.steps[(t.steps.time == at.time) & ~t.steps.coasted]
            ax.plot((now.lon - at.lon + 180) % 360 - 180, now.lat, "o", ms=9, color="#eda100",
                    mec=INK, mew=1, zorder=5)
            ax.plot(0, at.lat, "o", ms=20, mfc="none", mec="#4a3aa7", mew=2.5, zorder=6)
            ticks = np.arange(-60, 61, 30)
            ax.set(xlim=(-75, 75), ylim=(12, 78), xticks=ticks)
            ax.set_xticklabels([f"{(at.lon + q) % 360:.0f}°E" for q in ticks])
            ax.tick_params(colors=MUTED, labelsize=8)
            ax.set_title(f"{title}: {float(t.amplitude.sel(time=at.time).sel(longitude=at.lon, latitude=at.lat, method='nearest')):.0f} m/s in the ring",
                         fontsize=10, color=INK)
        line[0].set_ylabel(f"packet {track}\n{at.time:%d Apr %Hz}\nlatitude (°N)", color=INK)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", color="#eda100", mec=INK, ms=9, label="markers"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#4a3aa7", mew=2.5, ms=16,
               label="the total-band packet without a zonal marker"),
        Line2D([], [], color=INK, label="smoothed amplitude, every 6 m/s from 14")],
        loc="outside upper center", ncols=3, frameon=False)
    fig.colorbar(im, ax=axes, shrink=0.4, label="v (m/s)")
    fig.savefig(path, dpi=80)


def main(out: Path) -> None:
    rows = pd.read_csv(out / "hours_total.csv", parse_dates=["time"])
    table, tracks, v = pd.read_csv(out / "packets_total.csv"), pd.read_pickle(out / "tracks.pkl"), load()
    tracks_figure(rows, table, out / "tracks.png")
    maps_figure(rows, tracks, v, out / "maps.png")
    with ProcessPoolExecutor(4) as workers:
        fields = dict(zip(BANDS, workers.map(band, BANDS), strict=True))
    use = rows[rows.track.isin(table.track)]
    k = ((use.time - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h")).round().astype(int).values
    i = np.abs(v.latitude.values[:, None] - use.lat.values).argmin(0)
    j = np.abs(v.longitude.values[:, None] - use.lon.values).argmin(0)
    use = use.assign(**{n: f.values[k, i, j] for n, f in fields.items()}, zonal=use.other,
                     group=use.track.map(table.set_index("track").fate))
    print("median smoothed amplitude (m/s) at the markers of the total-band packets")
    for key in ("track", "group", "state"):
        print("\n" + use.groupby(key)[[*BANDS, "zonal", "wind"]].median().round(1).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
