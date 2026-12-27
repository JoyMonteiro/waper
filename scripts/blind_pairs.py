"""Sixty pairs of packets for Joy to judge, blind to the votes. April to November 2024.

    PYTHONPATH=.:scripts python scripts/blind_pairs.py votes|pick|draw OUTDIR

The rules are in ``datasets/experiments/2026-12-25-blind-pairs.md``, written before the first run.
``votes`` tracks five days around each map and writes ``packets.csv`` and ``pairs.csv``; ``pick`` draws 30 pairs
from each pile into ``picks.csv``; ``draw`` makes one polar map per day. None of them prints a vote or a
label of a pair: only ``pick`` prints anything about the piles, their total sizes.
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
import vote_triage
from cartopy.io import shapereader
from movie_fields_april import WIND
from probe_cosine_weight import config

from waper.io.fields import load_v
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
DATES = [pd.Timestamp(2024, month, day, 12) for month in range(4, 12) for day in (5, 25)]
SOUTH = 15


def load(now: pd.Timestamp):
    first, last = now.normalize() - pd.Timedelta("2D"), now.normalize() + pd.Timedelta("71h")
    return load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{now:%Y%m}.nc", start=f"{first:%Y-%m-%dT%H}",
                  end=f"{last:%Y-%m-%dT%H}", coarsen=None).load()


def day(now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = load(now)
    result = track_packets(v, config("total"))
    seen = result.steps[~result.steps.coasted]
    life = seen.groupby("track_id").time.agg(lambda x: x.max() - x.min())
    here = seen[(seen.time == now) & seen.track_id.map(life >= pd.Timedelta("24h"))].sort_values("lon")
    here = pd.DataFrame({"map": f"{now:%Y-%m-%d}", "packet": np.arange(1, len(here) + 1),
                         "lon": here.lon.values, "lat": here.lat.values})
    if len(here) < 2:
        return here, pd.DataFrame()
    k = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    known = [{n} for n in here.packet]  # no reading yet: every packet alone
    pairs = vote_triage.votes((k, v.isel(time=k).copy(), result.basins.values[k],
                               result.amplitude.sel(time=now).values,
                               list(zip(here.packet, here.lon, here.lat, strict=True)), known))
    return here, pairs.drop(columns="joy").assign(map=f"{now:%Y-%m-%d}")


def votes(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as workers:
        packets, pairs = zip(*workers.map(day, DATES), strict=True)
    pd.concat(packets).to_csv(out / "packets.csv", index=False)
    pd.concat(pairs).to_csv(out / "pairs.csv", index=False)
    print("packets on each map:", pd.concat(packets).groupby("map").size().to_dict())


def pick(out: Path) -> None:
    if (out / "picks.csv").exists():
        raise FileExistsError("the sample is already drawn")
    pairs = pd.read_csv(out / "pairs.csv")
    pairs["disputed"] = pairs[vote_triage.VOTES].nunique(axis=1) > 1
    rng = np.random.default_rng(20261225)
    chosen = [g.sample(30, random_state=rng) for _, g in pairs.groupby("disputed")]
    picks = pd.concat(chosen).sample(frac=1, random_state=rng).sort_values("map", kind="stable")
    picks.insert(0, "question", np.arange(1, len(picks) + 1))
    picks.to_csv(out / "picks.csv", index=False)
    print(f"{len(pairs)} pairs, {(~pairs.disputed).sum()} agreed, {pairs.disputed.sum()} disputed")


def polar(lon, lat):
    """North-polar stereographic, 0°E at the bottom and 90°E to the right."""
    r, a = np.tan(np.deg2rad(90 - np.asarray(lat)) / 2), np.deg2rad(lon)
    return r * np.sin(a), -r * np.cos(a)


def draw_day(job) -> None:
    now, here, questions, out = job
    v = load(now).sel(time=now)
    lat, lon = v.latitude.values, v.longitude.values
    x, y = polar(*np.meshgrid(np.append(lon, lon[0] + 360) - 0.5,
                              np.clip(np.append(lat + 0.5, lat[-1] - 0.5), 0, 90)))
    edge = np.tan(np.deg2rad(90 - SOUTH) / 2)
    rows = -(-len(questions) // 3)
    height = 8.55 + 0.45 * rows
    fig = plt.figure(figsize=(7.2, height), dpi=150)
    ax = fig.add_axes((0.0, (0.45 * rows + 0.45) / height, 1.0, 7.2 / height))
    rim = plt.Circle((0, 0), edge, fc="none", ec="#52514e", lw=1.5, zorder=4)
    ax.add_patch(rim)
    ax.pcolormesh(x, y, v.values, cmap=WIND, vmin=-50, vmax=50, rasterized=True).set_clip_path(rim)
    coast = shapereader.Reader(shapereader.natural_earth("110m", "physical", "coastline"))
    for shape in coast.geometries():
        for part in getattr(shape, "geoms", [shape]):
            c = np.asarray(part.coords)
            c = np.where(c[:, 1:] >= 0, c, np.nan)
            ax.plot(*polar(c[:, 0], c[:, 1]), color="#52514e", lw=0.9, alpha=0.7)[0].set_clip_path(rim)
    turn = np.linspace(0, 360, 361)
    for circle in (30, 60):
        ax.plot(*polar(turn, np.full(361, circle)), color="#52514e", lw=0.7, ls=":", alpha=0.8)
        ax.text(*polar(45, circle), f"{circle}°N", fontsize=11, color="#52514e", ha="center", va="center")
    for at, name in ((0, "0°"), (90, "90°E"), (180, "180°"), (270, "90°W")):
        ax.text(*(1.045 * np.array(polar(at, SOUTH))), name, fontsize=13, ha="center", va="center",
                rotation={90: 90, 270: 90}.get(at, 0))
    asked = set(questions.a) | set(questions.b)
    for m in here.itertuples():
        px, py = polar(m.lon, m.lat)
        on = m.packet in asked
        ax.plot(px, py, "o", ms=25, color="#ffd21f" if on else "white", mec="black" if on else "#8a8984",
                mew=2.2 if on else 1.5, zorder=6 if on else 5)
        ax.text(px, py, str(m.packet), fontsize=17, weight="bold" if on else "normal", ha="center",
                va="center_baseline", color="black" if on else "#52514e", zorder=7 if on else 5.5)
    ax.set(xlim=(-1.08 * edge, 1.08 * edge), ylim=(-1.08 * edge, 1.08 * edge), aspect="equal")
    ax.axis("off")
    fig.text(0.04, 1 - 0.42 / height, f"{now:%d %B %Y, %H} UTC", fontsize=21, weight="bold")
    fig.text(0.04, 1 - 0.75 / height, "v at 300 hPa. Red: southerly, blue: northerly", fontsize=13)
    fig.text(0.04, (0.45 * rows + 0.2) / height, "Same wavetrain?", fontsize=15, weight="bold")
    for i, q in enumerate(questions.itertuples()):
        fig.text(0.04 + 0.32 * (i % 3), (0.45 * (rows - 1 - i // 3) + 0.15) / height,
                 f"Q{q.question}:  {q.a} and {q.b}", fontsize=17)
    fig.savefig(out / f"pairs_{now:%m%d}.png")
    plt.close(fig)


def draw(out: Path) -> None:
    packets, picks = pd.read_csv(out / "packets.csv"), pd.read_csv(out / "picks.csv")
    jobs = [(now, packets[packets["map"] == f"{now:%Y-%m-%d}"], q, out) for now in DATES
            if len(q := picks[picks["map"] == f"{now:%Y-%m-%d}"][["question", "a", "b"]])]
    with ProcessPoolExecutor(4) as workers:
        list(workers.map(draw_day, jobs))
    for now, _, q, _ in jobs:
        print(f"{now:%d %b}: " + ", ".join(f"Q{x.question} {x.a}-{x.b}" for x in q.itertuples()))


if __name__ == "__main__":
    {"votes": votes, "pick": pick, "draw": draw}[sys.argv[1]](Path(sys.argv[2]))
