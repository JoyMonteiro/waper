"""Score the frozen wavetrain rule against Joy's grouping of 13, 15 and 17 October 2024, 12Z.

    JUDGE_MONTH=2024-10 PYTHONPATH=.:scripts python scripts/score_wavetrains.py OUTDIR

The test is in ``datasets/experiments/2026-12-24-wavetrain-labels.md``. Reads the output of
``november_judgement.py track`` and ``wavetrain_edges.py``. Score: mean of the share of Joy's same-train
pairs that a rule joins and the share of the other pairs that it keeps apart.
  frozen    : ``wavetrain_labels.labels`` as it is.
  no limits : the same without the limits on longitude and latitude.
  valley    : peaks are linked if the valley between them is shallower than 30% of the lower peak in
              at least half of the 3-hourly steps within 12 h; wavetrain = connected set.
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from november_links import joined_at
from wavetrain_labels import HALF_WINDOW, SHARE, labels

JOY = {36: [{3}, {6}, {1, 2, 4, 5, 7}],
       84: [{7, 9}, {1, 4, 6}, {10}, {8}],
       132: [{7, 11, 14, 17}, {9, 12}, {15}, {6, 13}, {16}]}


def valleys(job) -> dict:
    """Valley level over the lower peak, for each pair of peaks at one step."""
    field, cell = job
    return {(a, b): joined_at(field, cell[a], cell[b]) / min(field[cell[a]], field[cell[b]])
            for a, b in itertools.combinations(sorted(cell), 2)}


def valley_labels(out: Path, depth: float = 0.3) -> dict[int, list[set]]:
    amplitude = pd.read_pickle(out / "tracks.pkl")["total"].amplitude
    lat, lon = amplitude.latitude.values, amplitude.longitude.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    start = pd.Timestamp(amplitude.time.values[0])
    steps = sorted({j for k in JOY for j in range(k - HALF_WINDOW, k + HALF_WINDOW + 1, 3)})
    jobs = []
    for j in steps:
        here = rows[rows.time == start + pd.Timedelta(hours=j)]
        cell = {m.track: (int(np.abs(lat - m.lat).argmin()), int(np.abs(lon - m.lon).argmin()))
                for m in here.itertuples()}
        jobs.append((amplitude.values[j], cell))
    with ProcessPoolExecutor(4) as workers:
        ratio = dict(zip(steps, workers.map(valleys, jobs), strict=True))
    result = {}
    for k, groups in JOY.items():
        g = nx.Graph()
        g.add_nodes_from(set().union(*groups))
        for pair in itertools.combinations(sorted(g.nodes), 2):
            seen = [r[pair] for j, r in ratio.items() if abs(j - k) <= HALF_WINDOW and pair in r]
            if sum(x > 1 - depth for x in seen) >= SHARE * len(seen):
                g.add_edge(*pair)
        result[k] = sorted(nx.connected_components(g), key=min)
    return result


def pairs(groups: list[set]) -> dict[tuple, bool]:
    owner = {n: i for i, g in enumerate(groups) for n in g}
    return {p: owner[p[0]] == owner[p[1]] for p in itertools.combinations(sorted(owner), 2)}


def score(result: dict[int, list[set]]) -> str:
    same, other = [], []
    for k, groups in JOY.items():
        joy, rule = pairs(groups), pairs(result[k])
        if joy.keys() != rule.keys():
            raise ValueError(f"the peaks at step {k} differ: {groups} against {result[k]}")
        same += [rule[p] for p in joy if joy[p]]
        other += [not rule[p] for p in joy if not joy[p]]
    return (f"score {(np.mean(same) + np.mean(other)) / 2:.2f}: joins {sum(same)} of {len(same)} same-train "
            f"pairs, keeps apart {sum(other)} of {len(other)} others")


def text(groups: list[set]) -> str:
    return "  ".join("-".join(map(str, sorted(g))) for g in groups)


def main(out: Path) -> None:
    rules = {"frozen": labels(out), "no limits": labels(out, dlon=180, dlat=90),
             "valley": valley_labels(out)}
    for k, groups in JOY.items():
        print(f"\n{12 + k // 24} October 12Z\n  {'Joy':10s}", text(groups))
        for name, result in rules.items():
            print(f"  {name:10s}", text(result[k]))
    print()
    for name, result in rules.items():
        print(f"{name:10s}", score(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
