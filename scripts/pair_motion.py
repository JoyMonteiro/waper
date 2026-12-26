"""Exploration: do packets of one wavetrain move alike, and does that help the gradient link? 182 judged pairs.

    PYTHONPATH=.:scripts python scripts/pair_motion.py compute|score OUTDIR

Motion of a packet: the straight-line fit to its marker over the hours within 24 h (also 12 h) of the map, as
eastward and northward speed in m/s. Between two packets:
  speed gap : length of the difference of the two velocity vectors, m/s
  turn      : angle between the two directions of motion, degrees
Link: the highest gradient at which a chain of ridge-trough links joins the two packets (``blind_pair_gaps.py``).
Null: the velocities of the packets of each map are shuffled among them, 2000 times.
The pairs are Joy's 122 of September and October and the 60 blind ones. Nothing here was fixed beforehand.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from blind_pair_gaps import strongest
from blind_pairs import DATES, load
from probe_cosine_weight import config
from score_blind_pairs import YES
from split_then_merge import graphs, ingredients

from waper.io.fields import load_v
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / "datasets/figures"
EARLIER = {"2024-09": "2026-12-25-september", "2024-10": "2026-12-24-october"}


def velocity(track: pd.DataFrame, now: pd.Timestamp, half: int) -> tuple[float, float]:
    g = track[(track.time - now).abs() <= pd.Timedelta(f"{half}h")]
    if len(g) < half / 2:
        return np.nan, np.nan
    hours = (g.time - now) / pd.Timedelta("1h")
    lon = np.rad2deg(np.unwrap(np.deg2rad(g.lon.values)))
    east, north = np.polyfit(hours, lon, 1)[0], np.polyfit(hours, g.lat, 1)[0]
    metres = 111.2e3 / 3600
    return east * metres * np.cos(np.deg2rad(g.lat.mean())), north * metres


def day(job) -> tuple[pd.DataFrame, pd.DataFrame]:
    now, here, pairs, folder = job
    if folder:
        month = f"{now:%Y-%m}"
        v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{now:%Y%m}.nc", start=f"{month}-12T00",
                   end=f"{month}-18T23", coarsen=None).load()
        result = pd.read_pickle(FIGURES / folder / "tracks.pkl")["total"]
    else:
        v = load(now)
        result = track_packets(v, config("total"))
    k = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    basins, lat, lon = result.basins.values[k], v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    track = {m.packet: owner(m.lon, m.lat) for m in here.itertuples()}
    number = {t: p for p, t in track.items()}
    _, g = graphs(ingredients(v.isel(time=k).copy()), "chain", 3000)
    who = {n: number.get(owner(*d["coords"][:2])) for n, d in g.nodes(data=True)}
    links = [(who[a], who[b], w) for a, b, w in g.edges(data="weight")
             if who[a] and who[b] and who[a] != who[b]]
    seen = result.steps[~result.steps.coasted]
    rows = here.assign(map=f"{now:%Y-%m-%d}")
    for half in (12, 24):
        speed = [velocity(seen[seen.track_id == track[p]], now, half) for p in here.packet]
        rows[[f"u{half}", f"v{half}"]] = np.array(speed)
    return rows, pairs.assign(link=[strongest(links, q.a, q.b) for q in pairs.itertuples()])


def compute(out: Path) -> None:
    jobs = []
    packets, picks = pd.read_csv(out / "packets.csv"), pd.read_csv(out / "picks.csv")
    picks["joy"], picks["set"] = picks.question.isin(YES), "blind"
    for now in DATES:
        q = picks[picks["map"] == f"{now:%Y-%m-%d}"]
        jobs.append((now, packets[packets["map"] == f"{now:%Y-%m-%d}"], q, None))
    for folder in EARLIER.values():
        hours = pd.read_csv(FIGURES / folder / "hours.csv", parse_dates=["time"])
        votes = pd.read_csv(FIGURES / folder / "votes.csv").assign(set="earlier")
        for name, q in votes.groupby("map"):
            now = pd.Timestamp(name) + pd.Timedelta("12h")
            here = hours[hours.time == now].rename(columns={"track": "packet"})[["packet", "lon", "lat"]]
            jobs.append((now, here.reset_index(drop=True), q, folder))
    with ProcessPoolExecutor(5) as workers:
        rows, pairs = zip(*workers.map(day, jobs), strict=True)
    pd.concat(rows).to_csv(out / "motion.csv", index=False)
    pairs = pd.concat(pairs)
    if not ((pairs.link >= 0.03) == pairs.graph).all():
        raise ValueError("the label is not reproduced")
    pairs[["set", "map", "a", "b", "joy", "graph", "link", "valley", "km"]].to_csv(
        out / "motion_pairs.csv", index=False)


def gaps(pairs: pd.DataFrame, speeds: dict, half: int) -> tuple[np.ndarray, np.ndarray]:
    p = np.array([speeds[m, a, half] for m, a in zip(pairs["map"], pairs.a, strict=True)])
    q = np.array([speeds[m, b, half] for m, b in zip(pairs["map"], pairs.b, strict=True)])
    cos = (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1))
    return np.linalg.norm(p - q, axis=1), np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


def auc(x: np.ndarray, joy: np.ndarray) -> float:
    """Chance that a same-wavetrain pair has the smaller value."""
    ok = np.isfinite(x)
    d = x[ok & ~joy][None, :] - x[ok & joy][:, None]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def score(out: Path) -> None:
    move, pairs = pd.read_csv(out / "motion.csv"), pd.read_csv(out / "motion_pairs.csv")
    rng = np.random.default_rng(0)
    speeds = {(m["map"], m.packet, h): (m[f"u{h}"], m[f"v{h}"]) for _, m in move.iterrows() for h in (12, 24)}
    print(f"{len(move)} packets; no 24 h fit for {move.u24.isna().sum()}. Median eastward {move.u24.median():.1f}, "
          f"northward {move.v24.median():.1f}, |northward| {move.v24.abs().median():.1f} m/s; "
          f"moving west {(move.u24 < 0).mean():.0%}")
    print("chance that a same-wavetrain pair moves more alike than another (0.5 = no information)")
    for half in (12, 24):
        for i, name in enumerate(("speed gap", "turn")):
            x = gaps(pairs, speeds, half)[i]
            pairs[f"{name} {half}"] = x
            null = []
            for _ in range(2000):
                mixed = {}
                for m, g in move.groupby("map"):
                    for a, b in zip(g.packet, rng.permutation(g.packet), strict=True):
                        mixed[m, a, half] = speeds[m, b, half]
                null.append(auc(gaps(pairs, mixed, half)[i], pairs.joy.values))
            value = auc(x, pairs.joy.values)
            part = {s: round(auc(g[f"{name} {half}"].values, g.joy.values), 2) for s, g in pairs.groupby("set")}
            print(f"  {name:9s} +-{half} h: {value:.2f} {part}; shuffled {np.mean(null):.2f}, "
                  f"p = {(1 + (np.array(null) >= value).sum()) / 2001:.3f}")
    print(f"  for comparison, distance {auc(pairs.km.values, pairs.joy.values):.2f}, "
          f"link {auc(-pairs.link.values, pairs.joy.values):.2f}")
    print(pairs.groupby("joy")[["speed gap 24", "turn 24"]].describe(percentiles=[0.25, 0.5, 0.75])
          .round(1).T.to_string())
    print("\nlink at a threshold, then with a motion veto: right joins, wrong joins")
    for s, g in [("all", pairs), *pairs.groupby("set")]:
        print(f" {s}: {g.joy.sum()} yes, {(~g.joy).sum()} no")
        for x in (0.03, 0.025, 0.02, 0.015, 0.01):
            on = g.link >= x
            cells = [f"{(on & g.joy).sum():2d}/{(on & ~g.joy).sum():2d}"]
            for name, most in (("speed gap 24", 5), ("speed gap 24", 10), ("turn 24", 45), ("turn 24", 90)):
                keep = on & ~(g[name] > most)
                cells.append(f"{name[:-3]}<={most} {(keep & g.joy).sum():2d}/{(keep & ~g.joy).sum():2d}")
            print(f"   {x:.3f}  " + "   ".join(cells))


if __name__ == "__main__":
    {"compute": compute, "score": score}[sys.argv[1]](Path(sys.argv[2]))
