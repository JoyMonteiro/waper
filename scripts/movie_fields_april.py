"""Movie for a phone: v, smoothed amplitude and packet tracks, 12-18 April 2011, three fields.

    PYTHONPATH=.:scripts python scripts/movie_fields_april.py TRACKS.pkl OUT.mp4

TRACKS.pkl comes from ``probe_cosine_weight.py --part april``. Tracks of 24 h or more, with their
last 48 h. Numbers are those of the unweighted total band; elsewhere a marker has the number and colour of
the total-band packet it is paired with at that hour (within 1500 km), and is white if there is none.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from compare_fields_april import hourly, load
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patheffects import withStroke

WIND = LinearSegmentedColormap.from_list("wind", ["#2a78d6", "#f0efec", "#e34948"])
INK = "#0b0b0b"
COLOURS = ("#eda100", "#4a3aa7", "#1baf7a", "#e87ba4", "#0b0b0b", "#7a4a12", "#00a3b4")
PANELS = (("zonal", "Zonal, k 3–11"), ("total", "Total band, n 4–24"),
          ("total x cos", "Total band, v weighted by cos(latitude)"))
STATE: dict = {}


def prepare(tracks_path: str, folder: str) -> None:
    tracks, v = pd.read_pickle(tracks_path), load()
    marks = {}
    for name, _ in PANELS:
        t = tracks[name]
        rows = hourly(t, tracks["total"], v, np.zeros(v.shape, np.float32), 1500)
        life = rows.groupby("track").time.transform(lambda x: x.max() - x.min())
        marks[name] = rows[life >= pd.Timedelta("24h")]
    STATE.update(v=v, folder=folder, marks=marks,
                 amplitude={n: tracks[n].amplitude.values for n, _ in PANELS})


def draw(k: int) -> None:
    v = STATE["v"]
    now = pd.Timestamp(v.time.values[k])
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.6), dpi=150, sharex=True)
    fig.subplots_adjust(left=0.1, right=0.955, top=0.9, bottom=0.045, hspace=0.17)
    for ax, (name, title) in zip(axes, PANELS, strict=True):
        ax.pcolormesh(v.longitude, v.latitude, v.values[k], cmap=WIND, vmin=-50, vmax=50,
                      shading="nearest", rasterized=True)
        ax.contour(v.longitude, v.latitude, STATE["amplitude"][name][k], np.arange(14, 70, 8),
                   colors=INK, linewidths=0.7, alpha=0.7)
        m = STATE["marks"][name]
        m = m[(m.time <= now) & (m.time > now - pd.Timedelta("48h"))]
        for _, g in m.groupby("track"):
            last = g.iloc[-1]
            if now - last.time > pd.Timedelta("12h"):
                continue
            lon = last.lon + np.rad2deg(np.unwrap(np.deg2rad(g.lon.values))) - np.rad2deg(
                np.unwrap(np.deg2rad(g.lon.values)))[-1]
            known = g.by[g.by > 0]
            number = int(known.iloc[-1]) if last.by or len(known) else 0
            colour = COLOURS[number % len(COLOURS)] if number else "white"
            for shift in (-360, 0, 360):
                ax.plot(lon + shift, g.lat, color="white", lw=4.5, solid_capstyle="round")
                ax.plot(lon + shift, g.lat, color=colour if number else "#8a8984", lw=2.6)
                if last.time == now:
                    ax.plot(last.lon + shift, last.lat, "o", ms=11, color=colour, mec=INK, mew=1.5,
                            zorder=5)
            if last.time == now and number:
                ax.text(np.clip(last.lon, 8, 345) + 5, min(last.lat + 3, 73), str(number), fontsize=15,
                        weight="bold", color=INK, zorder=6, clip_on=True,
                        path_effects=[withStroke(linewidth=3.5, foreground="white")])
        ax.axhline(45, color=INK, lw=0.6, ls=":")
        ax.set(xlim=(0, 360), ylim=(15, 80), yticks=(30, 45, 60, 75), xticks=range(0, 361, 60))
        ax.set_yticklabels([f"{x}°N" for x in (30, 45, 60, 75)])
        ax.set_xticklabels([f"{x}°E" for x in range(0, 361, 60)])
        ax.tick_params(labelsize=11)
        ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=4)
    fig.text(0.1, 0.962, f"{now:%d April 2011, %H} UTC", fontsize=20, weight="bold")
    fig.text(0.1, 0.94, "red: southerly v, blue: northerly; contours: amplitude from 14 m/s",
             fontsize=11)
    fig.savefig(f"{STATE['folder']}/{k:04d}.png")
    plt.close(fig)


def main(tracks_path: str, out: str) -> None:
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(5, initializer=prepare, initargs=(tracks_path, folder)) as workers:
            list(workers.map(draw, range(168), chunksize=4))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i",
                        f"{folder}/%04d.png", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
