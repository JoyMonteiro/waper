"""Merge candidate tracks later, by one similarity: the mean gradient that links them over a window.

    PYTHONPATH=.:scripts python scripts/merge_candidate_tracks.py OCTOBER_DIR NOVEMBER_DIR

The two stages of Valsangkar et al. (2019, sections 2.3-2.4) with a similarity for wave trains. They make
all candidate tracks first and then cluster them in a moving window by the distance between tracks. Here
the candidates are the numbered peaks, and the similarity of two of them is the strongest edge that joins
their basins (m/s per km, 0 if none), averaged over the 3-hourly steps of the window at which both exist.
Groups are single-link clusters at one threshold, as in the paper; no limit on longitude or latitude.
Edges under 0.02 m/s per km were not kept and count as 0. Post hoc: Joy's October grouping was known.
  right, wrong : pairs joined at the three times that Joy joins (22) or keeps apart (65)
  kept         : share of joined pairs that are still joined 3 h later
  groups       : mean number of groups at a step, singles included
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from score_wavetrains import JOY, pairs

THRESHOLDS = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040)


def similarity(out: Path, half: int) -> tuple[dict, dict]:
    """Peaks alive at each step, and the windowed mean gradient of each pair."""
    hours = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    edges = pd.read_csv(out / "edges.csv")
    hours["k"] = ((hours.time - hours.time.min()) / pd.Timedelta("1h")).round().astype(int)
    alive = {k: set(g.track) for k, g in hours[hours.k % 3 == 0].groupby("k")}
    best = edges.groupby(["k", "a", "b"]).weight.max().to_dict()
    mean = {}
    for k in alive:
        near = [j for j in alive if abs(j - k) <= half]
        mean[k] = {p: np.mean([best.get((j, *p), 0.0) for j in near if set(p) <= alive[j]])
                   for p in itertools.combinations(sorted(alive[k]), 2)}
    return alive, mean


def groups(peaks: set, linked: dict, threshold: float) -> list[set]:
    g = nx.Graph()
    g.add_nodes_from(peaks)
    g.add_edges_from(p for p, w in linked.items() if w >= threshold)
    return sorted(nx.connected_components(g), key=min)


def main(october: Path, november: Path) -> None:
    for half in (0, 12, 24):
        data = {m: similarity(o, half) for m, o in (("Oct", october), ("Nov", november))}
        print(f"\nwindow {'one step' if not half else f'+-{half} h'}\n threshold  right wrong   kept Oct Nov   "
              "groups Oct Nov")
        for t in THRESHOLDS:
            found = {m: {k: groups(alive[k], mean[k], t) for k in alive} for m, (alive, mean) in data.items()}
            right = wrong = 0
            for k, joy in JOY.items():
                truth, rule = pairs(joy), pairs(found["Oct"][k])
                right += sum(truth[p] and rule[p] for p in truth)
                wrong += sum(not truth[p] and rule[p] for p in truth)
            kept, count = [], []
            for f in found.values():
                p = {k: pairs(g) for k, g in f.items()}
                ks = sorted(p)
                stay = [p[b][q] for a, b in itertools.pairwise(ks) for q, x in p[a].items()
                        if x and q in p[b]]
                kept.append(np.mean(stay) if stay else np.nan)
                count.append(np.mean([len(g) for g in f.values()]))
            print(f"   {t:.3f}     {right:3d}  {wrong:3d}      {kept[0]:.0%} {kept[1]:.0%}      "
                  f"{count[0]:.1f} {count[1]:.1f}   ",
                  " | ".join("  ".join("-".join(map(str, sorted(g))) for g in found["Oct"][k] if len(g) > 1)
                             for k in JOY))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
