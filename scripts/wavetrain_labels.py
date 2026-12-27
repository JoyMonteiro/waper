"""Hourly wavetrain labels for numbered peaks, from graph edges between them. A trial.

    PYTHONPATH=.:scripts python scripts/wavetrain_labels.py OUTDIR

Reads ``hours.csv`` (``november_judgement.py track``) and ``edges.csv`` (``wavetrain_edges.py``).
Rule, frozen in ``datasets/experiments/2026-12-24-wavetrain-labels.md``:
  1. An edge counts if its ends are at most 45 degrees of longitude (half a wave of zonal wavenumber 4)
     and 15 degrees of latitude (``lat_gate``) apart.
  2. Two peaks are linked at a time if such an edge joins their basins in at least half of the 3-hourly
     steps within 12 h of it at which both exist.
  3. A wavetrain is a set of peaks connected by links at that time.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

DLON, DLAT, HALF_WINDOW, SHARE = 45.0, 15.0, 12, 0.5


def labels(out: Path, dlon=DLON, dlat=DLAT, half=HALF_WINDOW, share=SHARE) -> dict[int, list[set]]:
    """The wavetrains at each 3-hourly step (hours since the start)."""
    hours = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    edges = pd.read_csv(out / "edges.csv")
    start = hours.time.min()
    hours["k"] = ((hours.time - start) / pd.Timedelta("1h")).round().astype(int)
    alive = {k: set(g.track) for k, g in hours[hours.k % 3 == 0].groupby("k")}
    good = edges[(edges.dlon <= dlon) & (edges.dlat <= dlat)]
    joined = {k: set(zip(g.a, g.b, strict=True)) for k, g in good.groupby("k")}
    result = {}
    for k in alive:
        g = nx.Graph()
        g.add_nodes_from(alive[k])
        for a, b in itertools.combinations(sorted(alive[k]), 2):
            steps = [j for j in alive if abs(j - k) <= half and {a, b} <= alive[j]]
            if sum((a, b) in joined.get(j, ()) for j in steps) >= share * len(steps):
                g.add_edge(a, b)
        result[k] = sorted(nx.connected_components(g), key=min)
    return result


def show(result, start, every=12, only=None) -> None:
    for k, groups in result.items():
        if k % every == 0:
            kept = [sorted(g & only if only else g) for g in groups]
            print(f"{start + pd.Timedelta(hours=k):%d %HZ}  ",
                  "  ".join("-".join(map(str, g)) for g in kept if g))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    first = pd.read_csv(folder / "hours.csv", parse_dates=["time"]).time.min()
    show(labels(folder), first)
