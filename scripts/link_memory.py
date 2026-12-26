"""Exploration: two thresholds for a wavetrain link, a strong one to start it and a weak one to keep it.

    PYTHONPATH=.:scripts python scripts/link_memory.py compute|score OUTDIR

Joy's idea (26 December 2026): identify on several thresholds, and when a link disappears for a step or two, keep
it if it still exists below the threshold. Here, for a direct link between two packets at the map hour:
  on if its gradient is at least 0.030 m/s per km, or
  on if it is at least WEAK now and at every hour back (or forward) to an hour, at most REACH hours
  away, at which it was at least 0.030.
``past`` looks back only, as a tracker running forward would; ``both`` also looks ahead. Packets joined by a
chain of such links are one wavetrain. Main setting, chosen before the first run: WEAK 0.020, REACH 12 h, both.
It helps only if it gives more right joins than a single lower threshold with as many wrong joins.
``compute`` writes the strongest link of every two packets, hourly within 12 h of each map, to ``links/``.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from blind_pairs import DATES, load
from pair_motion import EARLIER, FIGURES, REPO
from probe_cosine_weight import config
from split_then_merge import graphs, ingredients

from waper.io.fields import load_v
from waper.tracking.packets.tracker import track_packets

STRONG, AROUND = 0.030, 12


def field(now: pd.Timestamp, folder: str | None):
    """v over the days tracked around a map, and the track that owns each cell and hour."""
    if folder is None:
        v = load(now)
        return v, track_packets(v, config("total")).basins.values
    month = f"{now:%Y-%m}"
    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{now:%Y%m}.nc", start=f"{month}-12T00",
               end=f"{month}-18T23", coarsen=None).load()
    return v, pd.read_pickle(FIGURES / folder / "tracks.pkl")["total"].basins.values


def day(job) -> None:
    now, here, folder, target = job
    if target.exists():
        return
    v, basins = field(now, folder)
    k0 = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    lat, lon = v.latitude.values, v.longitude.values

    def owner(k, x, y):
        return int(basins[k, np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(k0, m.lon, m.lat): m.packet for m in here.itertuples()}
    best: dict[tuple, float] = {}
    for h in range(-AROUND, AROUND + 1):
        _, g = graphs(ingredients(v.isel(time=k0 + h).copy()), "chain", 3000)
        who = {n: number.get(owner(k0 + h, *d["coords"][:2])) for n, d in g.nodes(data=True)}
        for a, b, w in g.edges(data="weight"):
            if who[a] and who[b] and who[a] != who[b]:
                key = (h, *sorted((who[a], who[b])))
                best[key] = max(best.get(key, 0.0), w)
    rows = [(f"{now:%Y-%m-%d}", *key, w) for key, w in best.items()]
    pd.DataFrame(rows, columns=["map", "hour", "a", "b", "weight"]).to_csv(target, index=False)


def maps(out: Path) -> list[tuple]:
    """Map hour, its packets, and the folder of saved tracks (None: track again) of the 22 judged maps."""
    packets, found = pd.read_csv(out / "packets.csv"), []
    for now in DATES:
        found.append((now, packets[packets["map"] == f"{now:%Y-%m-%d}"], None))
    for folder in EARLIER.values():
        hours = pd.read_csv(FIGURES / folder / "hours.csv", parse_dates=["time"]).rename(columns={"track": "packet"})
        for name in pd.read_csv(FIGURES / folder / "votes.csv")["map"].unique():
            now = pd.Timestamp(name) + pd.Timedelta("12h")
            found.append((now, hours[hours.time == now][["packet", "lon", "lat"]], folder))
    return found


def compute(out: Path) -> None:
    (out / "links").mkdir(exist_ok=True)
    jobs = [(*m, out / "links" / f"{m[0]:%Y-%m-%d}.csv") for m in maps(out)]
    with ProcessPoolExecutor(5) as workers:
        list(workers.map(day, jobs))


def held(w: np.ndarray, weak: float, reach: int, sides: tuple) -> bool:
    """Whether the link with hourly gradients ``w`` (map hour in the middle) is on at the map hour."""
    if w[AROUND] >= STRONG:
        return True
    for side in sides:
        for h in range(reach + 1):
            x = w[AROUND + side * h]
            if x >= STRONG:
                return True
            if x < weak:
                break
    return False


def joins(links: dict, pairs: pd.DataFrame, rule) -> np.ndarray:
    graph = nx.Graph()
    for (m, a, b), w in links.items():
        if rule(w):
            graph.add_edge((m, a), (m, b))
    part = {n: i for i, c in enumerate(nx.connected_components(graph)) for n in c}
    return np.array([part.get((q[0], q[1]), -1) == part.get((q[0], q[2]), -2)
                     for q in pairs[["map", "a", "b"]].itertuples(index=False)])


def score(out: Path) -> None:
    table = pd.concat([pd.read_csv(f) for f in sorted((out / "links").glob("*.csv"))])
    pairs = pd.read_csv(out / "motion_pairs.csv")
    links: dict = {}
    for m, h, a, b, w in table.itertuples(index=False):
        links.setdefault((m, a, b), np.zeros(2 * AROUND + 1))[h + AROUND] = w
    if not (joins(links, pairs, lambda w: w[AROUND] >= STRONG) == pairs.graph).all():
        raise ValueError("the label is not reproduced")
    joy, blind = pairs.joy.values, (pairs["set"] == "blind").values

    def line(name, on):
        cells = [f"{(on & joy & s).sum():2d}/{(on & ~joy & s).sum():2d}" for s in (joy | ~joy, ~blind, blind)]
        print(f"  {name:28s} " + "   ".join(cells))

    print(f"right/wrong joins: all ({joy.sum()} yes, {(~joy).sum()} no), earlier, blind")
    print("one threshold")
    for x in (0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.018, 0.015):
        line(f"{x:.3f}", joins(links, pairs, lambda w, x=x: w[AROUND] >= x))
    for label, sides in (("both", (-1, 1)), ("past", (-1,))):
        print(f"strong 0.030, held by a weak one, {label}")
        for weak in (0.025, 0.020, 0.015, 0.010):
            for reach in (2, 6, 12):
                line(f"weak {weak:.3f}, {reach:2d} h",
                     joins(links, pairs, lambda w, a=weak, r=reach, s=sides: held(w, a, r, s)))
    w = np.array(list(links.values()))
    gaps = []
    for row in w:
        on = np.flatnonzero(row >= STRONG)
        gaps += [(b - a - 1, row[a + 1:b].min()) for a, b in pairwise(on) if b - a > 1]
    g = pd.DataFrame(gaps, columns=["hours", "weakest"])
    print(f"\n{(w.max(1) >= STRONG).sum()} links reach 0.030 within 12 h of a map; "
          f"they go off and come back {len(g)} times")
    g["length"] = pd.cut(g.hours, [0, 2, 6, 24], labels=["1-2 h", "3-6 h", "7 h or more"])
    print(g.groupby("length", observed=False).weakest.agg(
        gaps="size", above_020=lambda x: (x >= 0.02).sum(), above_010=lambda x: (x >= 0.01).sum(),
        no_link=lambda x: (x == 0).sum()).to_string())
    print("share of direct links on at an hour that are still on 1 h and 3 h later; links on per hour and map")
    rules = {"0.030": w >= STRONG, "0.020": w >= 0.020}
    for reach in (2, 24):
        on = np.zeros_like(w, dtype=bool)
        for i, row in enumerate(w):
            since = 99
            for h, x in enumerate(row):
                since = 0 if x >= STRONG else since + 1 if x >= 0.020 else 99
                on[i, h] = since <= reach
        rules[f"0.030, then 0.020 for {reach} h" if reach < 24 else "0.030, then 0.020, no limit"] = on
    for name, x in rules.items():
        kept = " ".join(f"{(x[:, :-n] & x[:, n:]).sum() / x[:, :-n].sum():.2f}" for n in (1, 3))
        print(f"  {name:28s} {kept}   {x.sum() / x.shape[1] / 22:.1f}")

if __name__ == "__main__":
    {"compute": compute, "score": score}[sys.argv[1]](Path(sys.argv[2]))
