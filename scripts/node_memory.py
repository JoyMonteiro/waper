"""Exploration: two levels for ridges and troughs, 20 m/s to start one and a weaker one to keep it.

    PYTHONPATH=.:scripts python scripts/node_memory.py compute|score OUTDIR

A point is a ridge or trough of WAPER's graph (its strongest extremum; extrema below 10 m/s are never found).
A point is on at an hour if
  its |v| is at least 20 m/s, or
  its |v| is at least KEEP now and in every hour back (or forward) to an hour, at most REACH hours away,
  at which it was at least 20 m/s. From one hour to the next a point is the nearest one of the same sign,
  if that is within 500 km.
Two packets are linked if a ridge of one and a trough of the other are both on and joined by at least 0.030 m/s
per km; chains of links are one wavetrain. Main setting, chosen before the first run: KEEP 15 m/s, REACH 12 h,
both directions in time. It helps only if no pair of single thresholds (points, links) gives as many right joins
with as few wrong ones. ``links held`` adds the memory of links of ``link_memory.py`` (0.020, 2 h).
``compute`` writes all points of 10 m/s or more and all links, hourly within 12 h of each map, to ``points/``.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import split_then_merge
from compare_fields_april import km
from link_memory import AROUND, STRONG, field, held, joins, maps
from probe_amplitude_ripple import default_config

START, STEP_KM = 20.0, 500.0


def day(job) -> None:
    now, here, folder, target = job
    if (target / f"{now:%Y-%m-%d}_links.csv").exists():
        return
    # the same graph, pruned of points below 10 m/s instead of 20 m/s
    weak = SimpleNamespace(**{**vars(default_config()), "node_pruning_threshold": 10})
    v, basins = field(now, folder)
    k0 = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    lat, lon = v.latitude.values, v.longitude.values

    def owner(k, x, y):
        return int(basins[k, np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(k0, m.lon, m.lat): m.packet for m in here.itertuples()}
    points, links = [], []
    for h in range(-AROUND, AROUND + 1):
        parts = split_then_merge.ingredients(v.isel(time=k0 + h).copy())
        split_then_merge.default_config, kept = (lambda: weak), split_then_merge.default_config
        try:
            _, g = split_then_merge.graphs(parts, "chain", 3000)
        finally:
            split_then_merge.default_config = kept
        name = {n: i for i, n in enumerate(g.nodes)}
        for n, d in g.nodes(data=True):
            x, y = d["coords"][:2]
            points.append((h, name[n], d["node_type"], x, y, abs(d["scalar"]), number.get(owner(k0 + h, x, y), 0)))
        links += [(h, name[a], name[b], w) for a, b, w in g.edges(data="weight")]
    pd.DataFrame(points, columns=["hour", "point", "kind", "lon", "lat", "speed", "packet"]).to_csv(
        target / f"{now:%Y-%m-%d}_points.csv", index=False)
    pd.DataFrame(links, columns=["hour", "a", "b", "weight"]).to_csv(
        target / f"{now:%Y-%m-%d}_links.csv", index=False)


def compute(out: Path) -> None:
    (out / "points").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as workers:
        list(workers.map(day, [(*m, out / "points") for m in maps(out)]))


def follow(points: pd.DataFrame, step: int) -> dict:
    """The point one hour later (step 1) or earlier (-1) for each (hour, point)."""
    by, found = dict(iter(points.groupby("hour"))), {}
    for h, g in by.items():
        if h + step not in by:
            continue
        o = by[h + step]
        d = km(g.lon.values[:, None], g.lat.values[:, None], o.lon.values, o.lat.values)
        d[g.kind.to_numpy(str)[:, None] != o.kind.to_numpy(str)] = np.inf
        for i, j in enumerate(d.argmin(1)):
            if d[i, j] <= STEP_KM:
                found[h, g.point.iloc[i]] = (h + step, o.point.iloc[j])
    return found


def alive(day_: dict, keep: float, reach: int, sides: tuple) -> set:
    speed, on = day_["speed"], set()
    for start in speed:
        for side in sides:
            at = start
            for _ in range(reach + 1):
                if at is None or speed[at] < keep:
                    break
                if speed[at] >= START:
                    on.add(start)
                    break
                at = day_[side].get(at)
    return on


def direct(days: dict, on) -> dict:
    """The strongest link of every two packets at each hour, between points that are on."""
    best: dict = {}
    for m, d in days.items():
        alive_here = on(d)
        for h, a, b, w in d["links"]:
            p, q = d["packet"][h, a], d["packet"][h, b]
            if p and q and p != q and (h, a) in alive_here and (h, b) in alive_here:
                row = best.setdefault((m, *sorted((p, q))), np.zeros(2 * AROUND + 1))
                row[h + AROUND] = max(row[h + AROUND], w)
    return best


def score(out: Path) -> None:
    pairs, days = pd.read_csv(out / "motion_pairs.csv"), {}
    for m in pairs["map"].unique():
        p, e = (pd.read_csv(out / "points" / f"{m}_{x}.csv") for x in ("points", "links"))
        key = list(zip(p.hour, p.point, strict=True))
        days[m] = {"speed": dict(zip(key, p.speed, strict=True)), "packet": dict(zip(key, p.packet, strict=True)),
                   "links": list(e.itertuples(index=False, name=None)), 1: follow(p, 1), -1: follow(p, -1)}
    joy, blind = pairs.joy.values, (pairs["set"] == "blind").values

    def above(level):
        return direct(days, lambda d: {n for n, s in d["speed"].items() if s >= level})

    single = {level: above(level) for level in (20, 18, 16, 15, 14, 12, 10)}
    base = joins(single[20], pairs, lambda w: w[AROUND] >= STRONG)
    if not (base == pairs.graph).all():
        raise ValueError("the label is not reproduced")
    count = {(level, x): joins(links, pairs, lambda w, x=x: w[AROUND] >= x) for level, links in single.items()
             for x in np.round(np.arange(0.015, 0.0451, 0.001), 3).tolist()}
    frontier = [((on & joy).sum(), (on & ~joy).sum(), key) for key, on in count.items()]

    def line(name, on):
        cells = [f"{(on & joy & s).sum():2d}/{(on & ~joy & s).sum():2d}" for s in (joy | ~joy, ~blind, blind)]
        right, _, key = max(f for f in frontier if f[1] <= (on & ~joy).sum())
        print(f"  {name:34s} " + "   ".join(cells) + f"   best single thresholds: {right} right {key}")

    print(f"right/wrong joins: all ({joy.sum()} yes, {(~joy).sum()} no), earlier, blind")
    print("single thresholds: points, links at 0.030")
    for level in single:
        line(f"points {level}", count[level, 0.03])
    held_links = {}
    for label, sides in (("both", (-1, 1)), ("past", (-1,))):
        print(f"points start at 20 m/s and are kept, {label}")
        for keep in (15, 12, 10):
            for reach in (2, 6, 12):
                links = direct(days, lambda d, k=keep, r=reach, s=sides: alive(d, k, r, s))
                held_links[label, keep, reach] = links
                line(f"keep {keep}, {reach:2d} h", joins(links, pairs, lambda w: w[AROUND] >= STRONG))
                line(f"keep {keep}, {reach:2d} h, links held",
                     joins(links, pairs, lambda w, s=sides: held(w, 0.020, 2, s)))

    print("\nbreaks of 1-2 h in links that reach 0.030 with points of 20 m/s")
    gaps = []
    for key, row in single[20].items():
        on = np.flatnonzero(row >= STRONG)
        for a, b in pairwise(on):
            if 1 < b - a <= 3:
                hours = slice(a + 1, b)
                gaps.append([row[hours].min() == 0] + [
                    links.get(key, np.zeros(len(row)))[hours].min() for links in
                    (single[15], single[10], held_links["both", 15, 12], held_links["both", 10, 12])])
    g = pd.DataFrame(gaps, columns=["no link", "points 15", "points 10", "kept at 15", "kept at 10"])
    print(f"{len(g)} breaks, {g['no link'].sum()} with no link at some hour; of these, bridged at 0.020 / 0.030:")
    lost = g[g["no link"]]
    for c in g.columns[1:]:
        print(f"  {c:11s} {(lost[c] >= 0.02).sum():2d} / {(lost[c] >= STRONG).sum():2d}")
    print("points of packet 3 on 25 August within 3 h of the map (no point of 20 m/s at the map):")
    p = pd.read_csv(out / "points/2024-08-25_points.csv")
    print(p[(p.packet == 3) & (p.hour.abs() <= 3)].round(1).to_string(index=False))


if __name__ == "__main__":
    {"compute": compute, "score": score}[sys.argv[1]](Path(sys.argv[2]))
