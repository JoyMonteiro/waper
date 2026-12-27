"""One movie per envelope: raw v, the envelope as a shaded region, and the tracks. Same month, same drawing.

    PYTHONPATH=.:scripts python scripts/movie_envelopes.py track|frame|movie OUTDIR [--jobs N]

``zimin``: zonal envelope with one-to-one overlap. ``monogenic``: monogenic envelope with many candidates grouped within 1000 km.
These are the best linkers of each envelope on the zoo (``datasets/experiments/2026-12-26-overlap-monogenic.md``). The month,
October 2024, was fixed before either movie was seen. Data from 2025 on is sealed.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import candidate_tracks as ct
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.io import shapereader
from matplotlib.patheffects import withStroke
from movie_fields_april import COLOURS, INK, WIND
from overlap_fields import arms

from waper.tracking.packets import tracker

MONTH, WEST, FLOOR = "202410", 60, 14.0
SHOWN = {"zimin": ("zonal, single", "Zimin envelope, simple overlap"),
         "monogenic": ("monogenic, many", "Monogenic envelope, many candidates")}
STATE: dict = {}


def follow(name: str) -> dict:
    """Tracks, envelope field and the envelopes (maxima and basins) they were linked from."""
    held = {}

    def keep(*args):
        held["args"] = args
        return ct.link(*args)
    tracker.link = keep
    try:
        out = arms(1000.0)[SHOWN[name][0]].tracks(ct.load(MONTH))
    finally:
        tracker.link = ct.link
    return {"steps": out.steps, "events": out.events, "amplitude": out.amplitude, "markers": held["args"][0]}


def track(out: Path) -> None:
    with ProcessPoolExecutor(2) as workers:
        for name, got in zip(SHOWN, workers.map(follow, SHOWN), strict=True):
            pd.to_pickle(got, out / f"{name}.pkl")
            life = got["steps"].groupby("track_id").time.agg(lambda t: (t.max() - t.min()) / pd.Timedelta("1h"))
            print(f"{name}: {len(life)} tracks, {(life >= 24).sum()} of 24 h or more; envelopes per step {np.mean([len(m) for m in got['markers']]):.1f}; "
                  f"share of 20-75N shaded {100 * float((got['amplitude'].sel(latitude=slice(75, 20)) >= FLOOR).mean()):.0f}%")


def prepare(out: str, name: str, folder: str) -> None:
    coast = shapereader.Reader(shapereader.natural_earth("110m", "physical", "coastline"))
    lines = [np.asarray(p.coords) for g in coast.geometries() for p in getattr(g, "geoms", [g])]
    got = pd.read_pickle(Path(out) / f"{name}.pkl")
    s = got["steps"].sort_values(["track_id", "time"])
    life = s.groupby("track_id").time.agg(lambda t: t.max() - t.min())
    first = s.groupby("track_id").first().sort_values(["time", "lon"])
    number = {t: i + 1 for i, t in enumerate(first.index[(life >= pd.Timedelta("24h")).reindex(first.index)])}
    span = s.groupby("track_id").time.agg(["min", "max"])
    colour: dict[int, str] = {}  # the colour used longest ago, so that tracks seen together differ
    free = dict.fromkeys(COLOURS, pd.Timestamp(0))
    for t in number:
        colour[t] = min(free, key=free.get)
        free[colour[t]] = max(free[colour[t]], span.loc[t, "max"])
    STATE.update(got, colour=colour, name=name, folder=folder, coast=lines, v=ct.load(MONTH), steps=s, number=number)


def draw(k: int) -> None:
    v, env, found = STATE["v"], STATE["amplitude"], STATE["markers"][k]
    now = pd.Timestamp(v.time.values[k])
    fig = plt.figure(figsize=(12.8, 6.0), dpi=150)
    ax = fig.add_axes((0.05, 0.075, 0.925, 0.785))
    three = lambda f: np.concatenate([f] * 3, axis=1)  # noqa: E731
    wide = lambda x: np.concatenate([x - 360, x, x + 360])  # noqa: E731
    lon, east = wide(v.longitude.values), WEST + 360
    ax.pcolormesh(lon, v.latitude, three(v.values[k]), cmap=WIND, vmin=-50, vmax=50, shading="nearest", rasterized=True)
    for line in STATE["coast"]:
        for shift in (0, 360):
            ax.plot(line[:, 0] + shift, line[:, 1], color="#52514e", lw=0.7, alpha=0.7)
    x, y, e = wide(env.longitude.values), env.latitude.values, three(env.values[k])
    inside = (np.abs(y) >= 20) & (np.abs(y) <= 75)
    ax.contourf(x, y[inside], e[inside], levels=[FLOOR, 1e3], colors=["#3b3a37"], alpha=0.30)
    ax.contour(x, y[inside], e[inside], levels=[FLOOR], colors=[INK], linewidths=1.6)
    basin = three(found.basin)
    for j in range(len(found)):  # where one shaded region holds several envelopes, the line between them
        ax.contour(x, y[inside], (basin[inside] == j).astype(float), levels=[0.5], colors=[INK], linewidths=0.7, linestyles="dashed")
    s = STATE["steps"]
    s = s[(s.time <= now) & (s.time > now - pd.Timedelta("48h"))]
    for t, g in s.groupby("track_id"):
        last, n = g.iloc[-1], STATE["number"].get(t)
        if n is None or now - last.time > pd.Timedelta("12h"):
            continue
        path = np.rad2deg(np.unwrap(np.deg2rad(g.lon.values)))
        path += last.lon - path[-1]
        colour = STATE["colour"][t]
        for shift in (-360, 0, 360, 720):
            ax.plot(path + shift, g.lat, color="white", lw=6, solid_capstyle="round", zorder=4)
            ax.plot(path + shift, g.lat, color=colour, lw=3.4, zorder=4)
            at = last.lon + shift
            if last.time == now and WEST <= at < east:
                ax.plot(at, last.lat, "o", ms=13, color=colour, mec="white", mew=2, zorder=6)
                side = -1 if at > east - 12 else 1
                ax.text(at + 3.5 * side, min(last.lat + 2, 74), str(n), fontsize=20, weight="bold", ha="left" if side > 0 else "right",
                        color=INK, zorder=7, path_effects=[withStroke(linewidth=4.5, foreground="white")])
    numbered = {(r.lon % 360, r.lat) for r in s[(s.time == now) & s.track_id.isin(STATE["number"])].itertuples()}
    for a, b in zip(found.lon % 360, found.lat, strict=True):
        if (a, b) not in numbered:
            ax.plot(a if a >= WEST else a + 360, b, "o", ms=8, color="white", mec=INK, mew=1.6, zorder=5)
    ticks = list(range(WEST, east + 1, 60))
    names = ["0°" if t % 360 == 0 else "180°" if t % 360 == 180 else f"{t % 360}°E" if t % 360 < 180 else f"{360 - t % 360}°W" for t in ticks]
    ax.set(xlim=(WEST, east), ylim=(15, 80), yticks=(30, 45, 60, 75), xticks=ticks)
    ax.set_yticklabels([f"{t}°N" for t in (30, 45, 60, 75)])
    ax.set_xticklabels(names)
    ax.tick_params(labelsize=13)
    fig.text(0.05, 0.935, SHOWN[STATE["name"]][1], fontsize=21, weight="bold")
    fig.text(0.975, 0.935, f"{now:%d %b %Y, %H} UTC", fontsize=21, weight="bold", ha="right")
    fig.text(0.05, 0.885, "Red/blue: raw southerly/northerly wind, 300 hPa.  Grey: envelope of 14 m/s or more.  Lines: tracks, last 48 h", fontsize=13.5)
    fig.savefig(f"{STATE['folder']}/{k:04d}.png")
    plt.close(fig)


def frame(out: Path, jobs: int) -> None:
    for name in SHOWN:
        folder = out / f"frames_{name}"
        folder.mkdir(exist_ok=True)
        prepare(str(out), name, str(folder))
        for k in (50, 62):
            draw(k)


def movie(out: Path, jobs: int) -> None:
    for name in SHOWN:
        with tempfile.TemporaryDirectory() as folder:
            steps = len(pd.read_pickle(out / f"{name}.pkl")["markers"])
            with ProcessPoolExecutor(jobs, initializer=prepare, initargs=(str(out), name, folder)) as workers:
                list(workers.map(draw, range(steps), chunksize=4))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", f"{folder}/%04d.png", "-c:v", "libx264", "-crf", "21",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}_october_2024.mp4")], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("track", "frame", "movie"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "track":
        track(args.out)
    else:
        {"frame": frame, "movie": movie}[args.what](args.out, args.jobs)


if __name__ == "__main__":
    main()
