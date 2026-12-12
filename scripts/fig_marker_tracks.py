"""Figures for tracking reset Task 0.3: is each long marker track one packet?

Reads the track table written by ``probe_envelope_markers.py`` (final rung, one setting) and
recomputes the smoothed amplitude fields with the same pipeline. Writes:

  hovmoller.png            v (40-60N mean) and each field's E (max over 30-70N) against
                           longitude and time, marker tracks >= 24 h overlaid
  maps_<field>.png         daily 12Z NH maps: E shaded, v = +-15 m/s contoured, markers,
                           the longest track's path so far in red
  atlantic_<field>.png     6-hourly maps, Apr 13 12Z to Apr 15 12Z, 110W-40E

    python scripts/fig_marker_tracks.py datasets/forecast_bust_hourly.nc \
        datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv OUTDIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from probe_envelope_markers import FIELDS, LAT_NH, LON, amplitude, load_nh, smooth

PC = ccrs.PlateCarree()
COLORS = plt.get_cmap("tab20").colors


def _cyc(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.append(LON, 360.0), np.concatenate([a, a[..., :1]], axis=-1)


def hovmoller(times, V, E, tracks, out: Path) -> None:
    band_v = (LAT_NH >= 40) & (LAT_NH <= 60)
    band_e = (LAT_NH >= 30) & (LAT_NH <= 70)
    hrs = (times - times[0]) / np.timedelta64(1, "h")
    fig, axes = plt.subplots(1, 3, figsize=(18, 9), sharey=True, constrained_layout=True)
    im = axes[0].pcolormesh(LON, hrs, V[:, band_v].mean(axis=1), cmap="RdBu_r", vmin=-25,
                            vmax=25, shading="auto")
    fig.colorbar(im, ax=axes[0], orientation="horizontal", shrink=0.8, label="v, 40-60N mean (m/s)")
    axes[0].set_title("v (40-60N mean); tracks: monogenic solid, zonal dashed")
    for c, field in enumerate(FIELDS, start=1):
        im = axes[c].pcolormesh(LON, hrs, E[field][:, band_e].max(axis=1), cmap="magma",
                                vmin=0, vmax=45, shading="auto")
        fig.colorbar(im, ax=axes[c], orientation="horizontal", shrink=0.8,
                     label=f"{field} E, max over 30-70N (m/s)")
        axes[c].set_title(f"{field} E; its marker tracks >= 24 h")
    for field, ls in (("monogenic", "-"), ("zonal", "--")):
        g = tracks[tracks.field == field]
        c_ax = 1 + list(FIELDS).index(field)
        for i, (k, tr) in enumerate(sorted(g.groupby("track"), key=lambda x: -len(x[1]))):
            if len(tr) < 24:
                continue
            th = (tr.time.values - times[0]) / np.timedelta64(1, "h")
            lon = tr.lon.values.astype(float)
            lon = np.where(np.abs(np.diff(lon, prepend=lon[0])) > 180, np.nan, lon)  # break at 0/360
            col = COLORS[i % len(COLORS)]
            axes[c_ax].plot(lon, th, color=col, lw=2.5)
            axes[c_ax].text(tr.lon.values[0], th[0], str(k), color=col, fontsize=9,
                            va="bottom", fontweight="bold")
            axes[0].plot(lon, th, ls, color="k", lw=1.2)
    for ax in axes:
        ax.set_xlim(0, 360)
        ax.set_xlabel("longitude (E)")
        ax.set_xticks(range(0, 361, 60))
    axes[0].set_ylim(hrs[-1], 0)
    axes[0].set_yticks(range(0, int(hrs[-1]) + 1, 24))
    axes[0].set_yticklabels([str(t)[5:13] for t in times[::24]])
    fig.savefig(out / "hovmoller.png", dpi=100)
    plt.close(fig)


def _map(ax, V_t, E_t, marks, title, vmax=45):
    lon_c, e_c = _cyc(E_t)
    _, v_c = _cyc(V_t)
    ax.pcolormesh(lon_c, LAT_NH, e_c, cmap="magma", vmin=0, vmax=vmax, transform=PC,
                  shading="auto")
    ax.contour(lon_c, LAT_NH, v_c, levels=[-15, 15], colors=["#7fbfff", "w"], linewidths=0.6,
               transform=PC)
    for la, lo, col, lab in marks:
        ax.plot(lo, la, "o", color=col, ms=7, mec="k", transform=PC)
        if lab:
            ax.text(lo + 2, la + 1, lab, color=col, fontsize=9, fontweight="bold", transform=PC,
                    clip_on=True)
    ax.coastlines(lw=0.4, color="0.7")
    ax.set_title(title, fontsize=9)


def daily_maps(times, V, E, tracks, field, out: Path) -> None:
    g = tracks[tracks.field == field]
    longest = max(g.groupby("track"), key=lambda x: len(x[1]))[1]
    idx = [i for i, t in enumerate(times) if str(t)[11:13] == "12"]
    proj = ccrs.NorthPolarStereo(central_longitude=60)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), subplot_kw={"projection": proj},
                             constrained_layout=True)
    for ax, i in zip(axes.flat, idx, strict=False):
        t = times[i]
        now = g[g.time == t]
        marks = [(r.lat, r.lon, "r" if r.track == longest.track.iloc[0] else "c", str(r.track))
                 for r in now.itertuples()]
        _map(ax, V[i], E[field][i], marks, f"{field}  {str(t)[:13]}")
        past = longest[longest.time <= t]
        ax.plot(past.lon, past.lat, "r-", lw=2, transform=ccrs.Geodetic())
        ax.set_extent([-180, 180, 20, 90], PC)
    axes.flat[-1].remove()
    fig.suptitle(f"{field}: E shaded (m/s, 0-45), v = +15 white / -15 blue, markers; red = "
                 f"longest track ({len(longest)} h)", fontsize=12)
    fig.savefig(out / f"maps_{field}.png", dpi=90)
    plt.close(fig)


def atlantic_maps(times, V, E, tracks, field, out: Path) -> None:
    g = tracks[tracks.field == field]
    show = [np.datetime64("2011-04-13T12") + np.timedelta64(6 * k, "h") for k in range(9)]
    proj = ccrs.PlateCarree(central_longitude=-35)
    fig, axes = plt.subplots(3, 3, figsize=(19, 8.5), subplot_kw={"projection": proj},
                             constrained_layout=True)
    ids = sorted(g.track.unique())
    for ax, t in zip(axes.flat, show, strict=True):
        i = int(np.nonzero(times == t)[0][0])
        now = g[g.time == t]
        marks = [(r.lat, r.lon, COLORS[ids.index(r.track) % len(COLORS)], str(r.track))
                 for r in now.itertuples()]
        _map(ax, V[i], E[field][i], marks, f"{field}  {str(t)[:13]}")
        ax.set_extent([-110, 40, 20, 80], PC)
    fig.suptitle(f"{field}: Atlantic, 6-hourly. E shaded, v = +-15 contoured, markers labelled "
                 "by track id", fontsize=12)
    fig.savefig(out / f"atlantic_{field}.png", dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("tracks")
    ap.add_argument("out")
    ap.add_argument("--setting", default="plan_h5_f14")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(args.tracks, parse_dates=["time"])
    tracks = tracks[tracks.setting == args.setting]
    da = load_nh(args.data, "2011-04-12T00", "2011-04-18T23", method="block")
    times = da.time.values
    V = da.values.astype(float)
    E = {f: smooth(amplitude(V, f), "t21") for f in FIELDS}
    hovmoller(times, V, E, tracks, out)
    for field in FIELDS:
        daily_maps(times, V, E, tracks, field, out)
        atlantic_maps(times, V, E, tracks, field, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
