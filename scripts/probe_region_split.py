"""Does collapsing a long ridge into one graph point explain the links the wavetrain rule missed?

    JUDGE_MONTH=2024-10 PYTHONPATH=.:scripts python scripts/probe_region_split.py OUTDIR

WAPER puts one node at the strongest extremum of each cluster, and DBSCAN chains all extrema of a connected
region that lie within ``cluster_max_eps_km`` of the next one. This reruns the graph with three radii:
3000 km (the default), 1000 km, and 1 km, which gives every extremum its own node. Post hoc: written after
``score_wavetrains.py`` had been run. Prints, within 12 h of the three times Joy read:
  span   : share of steps with a cluster whose extrema of 20 m/s or more spread over 15 degrees of latitude;
  links  : steps at which an edge within the limits of ``wavetrain_labels.py`` joins two peaks;
  labels : the wavetrains of the frozen rule on those edges, and their score.
"""

from __future__ import annotations

import dataclasses
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from november_judgement import load
from probe_amplitude_ripple import default_config
from score_wavetrains import JOY, score, text
from wavetrain_labels import DLAT, DLON, HALF_WINDOW, SHARE

from waper.interface.api import _identify_rwps

RADII = (3000.0, 1000.0, 1.0)
MISSED = ((1, 2), (2, 4), (2, 7), (1, 6), (7, 11), (7, 14), (14, 17), (7, 17), (11, 14))
WRONG = ((9, 17), (12, 17), (2, 3), (1, 7), (6, 14), (6, 15), (7, 16))


def links(job):
    k, radius, v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(x, y): n for n, x, y in here}
    data = _identify_rwps(v, dataclasses.replace(
        default_config(), edge_pruning_threshold=0.02, cluster_max_eps_km=radius))
    graph = data.pruned_graph
    joined = set()
    for a, b in graph.edges:
        p, q = (graph.nodes[n]["coords"][:2] for n in (a, b))
        i, j = (number.get(owner(*c), 0) for c in (p, q))
        if i and j and i != j and abs(p[1] - q[1]) <= DLAT and abs(
                (p[0] - q[0] + 180) % 360 - 180) <= DLON:
            joined.add((min(i, j), max(i, j)))
    spread = [np.ptp([e[0][1] for e in d["cluster_extrema"] if abs(e[2]) >= 20] or [0])
              for _, d in data.association_graph.nodes(data=True)]
    return k, radius, joined, max(spread, default=0.0)


def main(out: Path) -> None:
    v = load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    alive, jobs = {}, []
    for k in sorted({j for m in JOY for j in range(m - HALF_WINDOW, m + HALF_WINDOW + 1, 3)}):
        here = rows[rows.time == pd.Timestamp(v.time.values[k])]
        alive[k] = set(here.track)
        peaks = list(zip(here.track, here.lon, here.lat, strict=True))
        jobs += [(k, r, v.isel(time=k).copy(), basins[k], peaks) for r in RADII]
    with ProcessPoolExecutor(4) as workers:
        found = list(workers.map(links, jobs, chunksize=4))
    for radius in RADII:
        joined = {k: j for k, r, j, _ in found if r == radius}
        spans = np.array([s for _, r, _, s in found if r == radius])
        print(f"\nradius {radius:.0f} km: a cluster spans more than 15 degrees of latitude in "
              f"{(spans > 15).sum()} of {spans.size} steps; median of the widest {np.median(spans):.0f}")
        result = {}
        for m, groups in JOY.items():
            g = nx.Graph()
            g.add_nodes_from(set().union(*groups))
            counts = {}
            for a, b in itertools.combinations(sorted(g.nodes), 2):
                steps = [k for k in joined if abs(k - m) <= HALF_WINDOW and {a, b} <= alive[k]]
                hits = sum((a, b) in joined[k] for k in steps)
                counts[a, b] = f"{a}-{b} {hits}/{len(steps)}"
                if hits >= SHARE * len(steps):
                    g.add_edge(a, b)
            result[m] = sorted(nx.connected_components(g), key=min)
            print(f"  {12 + m // 24} Oct  Joy {text(groups)}  |  rule {text(result[m])}")
            print("     Joy same:", ", ".join(counts[p] for p in MISSED if p in counts),
                  "| Joy apart:", ", ".join(counts[p] for p in WRONG if p in counts))
        print("  ", score(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
