"""Track 12-18 November 2024 and make a movie from which Joy judges the packets, blind to strength.

    PYTHONPATH=.:scripts python scripts/november_judgement.py track|movie OUTDIR

The rules are in ``datasets/experiments/2026-12-24-november-judgement.md``, written before the first
run. ``track`` runs the total band (n 4-24) and the zonal field and writes ``tracks.pkl``,
``hours.csv`` and ``fates.csv``; it prints only when and where each packet is, never its strength. ``movie`` draws v,
coastlines and the tracks of 24 h or more with their last 48 h, on two overlapping halves of the
hemisphere. Needs ffmpeg and cartopy's 110 m coastline on disk.

The environment variable JUDGE_MONTH (default 2024-11) takes the same days of another month; it was added
for ``2026-12-24-wavetrain-labels.md``. Data from 2025 on is sealed and refused.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.io import shapereader
from compare_fields_april import hourly, packets, tilt_of
from matplotlib.patheffects import withStroke
from movie_fields_april import COLOURS, INK, WIND
from probe_cosine_weight import config

from waper.io.fields import load_v
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
HALVES = ((-20, 190), (170, 380))
STATE: dict = {}
MONTH = os.environ.get("JUDGE_MONTH", "2024-11")
if not "2024-04" <= MONTH <= "2024-12":
    raise ValueError(f"{MONTH} is outside the development data (2024-04 to 2024-12)")


def load():
    return load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{MONTH.replace('-', '')}.nc",
                  start=f"{MONTH}-12T00", end=f"{MONTH}-18T23", coarsen=None).load()


def run(name: str):
    return track_packets(load(), config(name))


def place(lon: float, lat: float) -> str:
    return f"{lon:.0f}E {lat:.0f}N"


def track(out: Path) -> None:
    v = load()
    with ProcessPoolExecutor(2) as workers:
        tracks = dict(zip(("total", "zonal"), workers.map(run, ("total", "zonal")), strict=True))
    pd.to_pickle(tracks, out / "tracks.pkl")
    rows = hourly(tracks["total"], tracks["zonal"], v, tilt_of(v), 1500)
    first = rows.sort_values("time").groupby("track").first()
    life = rows.groupby("track").time.agg(lambda x: x.max() - x.min())
    first = first[life >= pd.Timedelta("24h")].sort_values(["time", "lon"])
    number = {t: i + 1 for i, t in enumerate(first.index)}
    rows = rows[rows.track.isin(number)].assign(track=lambda x: x.track.map(number))
    rows.to_csv(out / "hours.csv", index=False)
    packets(rows).to_csv(out / "fates.csv", index=False)
    print(f"{len(number)} packets of 24 h or more, of {life.size} tracks")
    for n, g in rows.sort_values("time").groupby("track"):
        a, b, m = g.iloc[0], g.iloc[-1], g.iloc[len(g) // 2]
        print(f"{n:3d}  {a.time:%d %Hz} to {b.time:%d %Hz}  {place(a.lon, a.lat)} > "
              f"{place(m.lon, m.lat)} > {place(b.lon, b.lat)}")


def prepare(out: str, folder: str) -> None:
    coast = shapereader.Reader(shapereader.natural_earth("110m", "physical", "coastline"))
    lines = [np.asarray(part.coords) for shape in coast.geometries()
             for part in getattr(shape, "geoms", [shape])]
    STATE.update(v=load(), folder=folder, coast=lines,
                 marks=pd.read_csv(Path(out) / "hours.csv", parse_dates=["time"]))


def draw(k: int) -> None:
    v = STATE["v"]
    now = pd.Timestamp(v.time.values[k])
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 9.6), dpi=150)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.04, hspace=0.1)
    wide = np.concatenate([v.longitude.values - 360, v.longitude.values, v.longitude.values + 360])
    field = np.concatenate([v.values[k]] * 3, axis=1)
    m = STATE["marks"]
    m = m[(m.time <= now) & (m.time > now - pd.Timedelta("48h"))]
    for ax, (west, east) in zip(axes, HALVES, strict=True):
        use = (wide >= west - 1) & (wide <= east + 1)
        ax.pcolormesh(wide[use], v.latitude, field[:, use], cmap=WIND, vmin=-50, vmax=50,
                      shading="nearest", rasterized=True)
        for line in STATE["coast"]:
            for shift in (0, 360):
                ax.plot(line[:, 0] + shift, line[:, 1], color="#52514e", lw=0.8, alpha=0.8)
        for n, g in m.groupby("track"):
            last = g.iloc[-1]
            if now - last.time > pd.Timedelta("12h"):
                continue
            path = np.rad2deg(np.unwrap(np.deg2rad(g.lon.values)))
            path += last.lon - path[-1]
            colour = COLOURS[n % len(COLOURS)]
            for shift in (-360, 0, 360):
                ax.plot(path + shift, g.lat, color="white", lw=6, solid_capstyle="round")
                ax.plot(path + shift, g.lat, color=colour, lw=3.4)
                x = last.lon + shift
                if last.time == now and west <= x <= east:
                    ax.plot(x, last.lat, "o", ms=13, color=colour, mec="white", mew=2, zorder=5)
                    side = -1 if x > east - 14 else 1
                    ax.text(x + 4 * side, min(last.lat + 2.5, 74), str(n), fontsize=21, weight="bold",
                            ha="left" if side > 0 else "right", color=INK, zorder=6,
                            path_effects=[withStroke(linewidth=4.5, foreground="white")])
        ticks = range(-20 if west < 0 else 180, east + 1, 40) if west > 0 else range(0, 181, 40)
        ax.set(xlim=(west, east), ylim=(15, 80), yticks=(30, 45, 60, 75), xticks=list(ticks))
        ax.set_yticklabels([f"{x}°N" for x in (30, 45, 60, 75)])
        ax.set_xticklabels([f"{x}°E" if x <= 180 else f"{360 - x}°W" if x < 360 else f"{x - 360}°E"
                            for x in ticks])
        ax.tick_params(labelsize=13)
    fig.text(0.1, 0.945, f"{now:%d %B %Y, %H} UTC", fontsize=22, weight="bold")
    fig.text(0.1, 0.915, "v at 300 hPa. Red: southerly, blue: northerly", fontsize=14)
    fig.savefig(f"{STATE['folder']}/{k:04d}.png")
    plt.close(fig)


def movie(out: Path) -> None:
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(3, initializer=prepare, initargs=(str(out), folder)) as workers:
            list(workers.map(draw, range(168), chunksize=4))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5", "-i",
                        f"{folder}/%04d.png", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out / "judge.mp4")], check=True)


if __name__ == "__main__":
    {"track": track, "movie": movie}[sys.argv[1]](Path(sys.argv[2]))
