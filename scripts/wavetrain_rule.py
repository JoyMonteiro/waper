"""The wavetrain rule frozen on 25 December 2026, and its score against Joy's grouping.

    JUDGE_MONTH=2024-09 PYTHONPATH=.:scripts python scripts/wavetrain_rule.py OUTDIR GROUPS

Rule: every ridge and trough maximum of 20 m/s or more is a point. Two packets are in the same wavetrain when
the wind changes by at least 0.02 m/s per km between a ridge of one and a trough of the other; a wavetrain
is a set of packets connected in this way at that hour. "Changes by" is WAPER's edge weight: the
difference in v over the distance, times the zonal fraction of the direction; WAPER's edges join a ridge
to a trough across the zero line of v and leave out near-vertical ones.
A point belongs to the packet whose basin of the total-band amplitude it lies in.

GROUPS holds Joy's reading at 12Z on the 13th, 15th and 17th, days separated by "/", groups by spaces,
members by "-", e.g. "3 6 1-2 / 7-9 / 6-13". Every peak on a map must appear, or be listed as "?5" (unsure, left
out). The test is in ``datasets/experiments/2026-12-25-wavetrain-rule.md``. Beside the rule it scores
the same rule with WAPER's own clustering of the extrema (3000 km) at 0.030 m/s per km.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from november_judgement import load
from score_wavetrains import pairs
from split_then_merge import graphs, ingredients

HOURS = (36, 84, 132)
RULES = {"frozen rule": ("chain", 1, 0.020), "WAPER's clustering": ("chain", 3000, 0.030)}


def wavetrains(job) -> dict[str, list[set]]:
    """The wavetrains at one hour, for each of ``RULES``."""
    v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(x, y): n for n, x, y in here}
    parts, result = ingredients(v), {}
    for name, (kind, size, threshold) in RULES.items():
        _, graph = graphs(parts, kind, size)
        at = {n: number.get(owner(*d["coords"][:2])) for n, d in graph.nodes(data=True)}
        g = nx.Graph()
        g.add_nodes_from(number.values())
        g.add_edges_from((at[a], at[b]) for a, b, w in graph.edges(data="weight")
                         if w >= threshold and at[a] and at[b] and at[a] != at[b])
        result[name] = sorted(nx.connected_components(g), key=min)
    return result


def read(text: str) -> list[tuple[list[set], set]]:
    days = []
    for day in text.split("/"):
        words = day.split()
        days.append(([{int(n) for n in w.split("-")} for w in words if not w.startswith("?")],
                     {int(w[1:]) for w in words if w.startswith("?")}))
    return days


def main(out: Path, groups: str) -> None:
    joy = read(groups)
    v = load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    jobs = []
    for k, (known, unsure) in zip(HOURS, joy, strict=True):
        here = rows[rows.time == pd.Timestamp(v.time.values[k])]
        if set(here.track) != set().union(*known) | unsure:
            raise ValueError(f"step {k}: the map has {sorted(here.track)}")
        jobs.append((v.isel(time=k).copy(), basins[k], list(zip(here.track, here.lon, here.lat, strict=True))))
    with ProcessPoolExecutor(3) as workers:
        found = list(workers.map(wavetrains, jobs))

    def text(sets):
        return "  ".join("-".join(map(str, sorted(s))) for s in sorted(sets, key=min))

    for name in RULES:
        same, other = [], []
        print(f"\n{name}")
        for k, (known, unsure), result in zip(HOURS, joy, found, strict=True):
            rule = [s - unsure for s in result[name] if s - unsure]
            truth, ours = pairs(known), pairs(rule)
            same += [ours[p] for p in truth if truth[p]]
            other += [not ours[p] for p in truth if not truth[p]]
            print(f"  {12 + k // 24}th  Joy {text(known)}  |  rule {text(rule)}")
        print(f"  score {(np.mean(same) + np.mean(other)) / 2:.2f}: joins {sum(same)} of {len(same)} same-train pairs, "
              f"wrongly joins {len(other) - sum(other)} of {len(other)} others")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
