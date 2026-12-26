"""Split long regions hard, then merge peaks by their mean gradient. October 2024.

    JUDGE_MONTH=2024-10 PYTHONPATH=.:scripts python scripts/split_then_merge.py graph|score OUTDIR

Stage 1 (``graph``, writes ``split_edges.csv``): the crest-trough graph every 6 h, with the extrema of a
connected region grouped in one of two ways, on WAPER's own distance (along the ridge, plus its penalty
for dips):
  chain X : DBSCAN as WAPER does it; each extremum joins its neighbour if within X km (default 3000).
  cap X   : complete linkage; no group is longer than X km.
Every group is one node, at its strongest extremum. Node threshold 20 m/s; no edge threshold.
Stage 2 (``score``): two peaks are similar by the strongest edge between their basins (0 if none), averaged
over the window; groups are single-link clusters at one threshold. No limit on longitude or latitude.
"short too" lets peaks that live less than 24 h take part in the chaining (Joy did not see them).
Post hoc: Joy's grouping was known. The distances are computed once per step and regrouped.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from november_judgement import load
from probe_amplitude_ripple import default_config
from score_wavetrains import JOY, pairs
from sklearn.cluster import DBSCAN, AgglomerativeClustering

from waper.identification import rwp_graph, topology
from waper.interface import api

VARIANTS = (("chain", 3000), ("chain", 1000), ("chain", 500), ("cap", 4000), ("cap", 3000), ("cap", 2000),
            ("chain", 1))
STEP = 6


class GraphReady(Exception):
    """Stops ``_identify_rwps`` once the extrema and their distances are known."""


def ingredients(v) -> dict:
    """Extrema, zero contour and the distances between extrema of a region, from WAPER's own code."""
    matrices, seen = [], {}

    class Record:
        def __init__(self, **kwargs):
            pass

        def fit_predict(self, distance):
            matrices.append(distance)
            return np.zeros(len(distance), dtype=int)

    def stop(maxima, minima, contour, name):
        seen.update(maxima=maxima, minima=minima, contour=contour, name=name)
        raise GraphReady

    cluster, association = topology.cluster, rwp_graph.compute_association_graph
    topology.cluster = SimpleNamespace(DBSCAN=Record)
    rwp_graph.compute_association_graph = stop
    try:
        api._identify_rwps(v, default_config())
    except GraphReady:
        pass
    finally:
        topology.cluster, rwp_graph.compute_association_graph = cluster, association
    order = iter(matrices)
    for which in ("maxima", "minima"):
        region = np.asarray(seen[which].point_data["RegionId"])
        members = [np.flatnonzero(region == r) for r in np.unique(region)]
        seen[which + " regions"] = [(m, next(order) if len(m) > 1 else None) for m in members]
    if next(order, None) is not None:
        raise RuntimeError("more distance matrices than regions")
    return seen


def graphs(parts: dict, kind: str, size: float):
    """The association graph and the pruned graph for one way of grouping the extrema."""
    for which in ("maxima", "minima"):
        points = parts[which]
        label, first = np.empty(points.n_points, dtype=int), 0
        for members, distance in parts[which + " regions"]:
            if distance is None:
                found = np.zeros(1, dtype=int)
            elif kind == "chain":
                found = DBSCAN(eps=size, min_samples=1, metric="precomputed").fit_predict(distance)
            else:
                found = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="complete",
                                                distance_threshold=size).fit_predict(distance)
            label[members] = found + first
            first += found.max() + 1
        points.point_data["Cluster ID"] = label
    c = default_config()
    whole = rwp_graph.compute_association_graph(*(parts[x] for x in ("maxima", "minima", "contour", "name")))
    kept = rwp_graph.prune_association_graph_nodes(whole, scalar_threshold=c.node_pruning_threshold)
    return whole, rwp_graph.prune_association_graph_edges(
        kept, 0.0, c.max_edge_weight, c.min_longitude_separation, c.max_aspect_ratio)


def step(job) -> tuple[list, list]:
    k, v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(node):
        x, y = node["coords"][:2]
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()]): n
              for n, x, y in here}
    edges, spans, parts = [], [], ingredients(v)
    for kind, size in VARIANTS:
        whole, graph = graphs(parts, kind, size)
        at = {n: owner(d) for n, d in graph.nodes(data=True)}
        for a, b, d in graph.edges(data=True):
            i, j = (number.get(at[n], -at[n]) for n in (a, b))
            if at[a] and at[b] and i != j:
                edges.append((f"{kind} {size}", k, min(i, j), max(i, j), d["weight"]))
        for _, d in whole.nodes(data=True):
            y = [e[0][1] for e in d["cluster_extrema"] if abs(e[2]) >= 20]
            if y:
                spans.append((f"{kind} {size}", k, len(y), max(y) - min(y)))
    return edges, spans


def make(out: Path) -> None:
    v = load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    jobs = []
    for k in range(min(JOY) - 24, max(JOY) + 25, STEP):
        here = rows[rows.time == pd.Timestamp(v.time.values[k])]
        jobs.append((k, v.isel(time=k).copy(), basins[k],
                     list(zip(here.track, here.lon, here.lat, strict=True))))
    with ProcessPoolExecutor(4) as workers:
        done = list(workers.map(step, jobs))
    pd.DataFrame([r for e, _ in done for r in e], columns=["variant", "k", "a", "b", "weight"]).to_csv(
        out / "split_edges.csv", index=False)
    pd.DataFrame([r for _, s in done for r in s], columns=["variant", "k", "extrema", "span"]).to_csv(
        out / "split_spans.csv", index=False)


def tally(edges: pd.DataFrame, alive: dict, half: int, threshold: float, short: bool):
    best = edges.groupby(["k", "a", "b"]).weight.max()
    right = wrong = 0
    shown = []
    for k, joy in JOY.items():
        steps = [j for j in alive if abs(j - k) <= half]
        total = best[best.index.get_level_values("k").isin(steps)].groupby(["a", "b"]).sum()
        g = nx.Graph()
        g.add_nodes_from(set().union(*joy))
        for (a, b), w in total.items():
            both = sum({a, b} <= alive[j] for j in steps)
            allowed = (a in g and b in g and min(a, b) > 0) or (short and {a, b} <= alive[k])
            if both and allowed and w / both >= threshold:
                g.add_edge(a, b)
        wanted = set().union(*joy)
        found = [c & wanted for c in nx.connected_components(g) if c & wanted]
        truth, rule = pairs(joy), pairs(found)
        right += sum(truth[p] and rule[p] for p in truth)
        wrong += sum(not truth[p] and rule[p] for p in truth)
        shown.append("  ".join("-".join(map(str, sorted(c))) for c in sorted(found, key=min) if len(c) > 1))
    return right, wrong, " | ".join(shown)


def report(out: Path) -> None:
    edges, spans = pd.read_csv(out / "split_edges.csv"), pd.read_csv(out / "split_spans.csv")
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    rows["k"] = ((rows.time - rows.time.min()) / pd.Timedelta("1h")).round().astype(int)
    alive = {}
    for k in range(min(JOY) - 24, max(JOY) + 25, STEP):
        alive[k] = set(rows[rows.k == k].track) | {-int(i) for i in np.unique(basins[k]) if i}
    print("regions with an extremum of 20 m/s or more: share spanning over 15 degrees of latitude, widest")
    order = [f"{a} {b}" for a, b in VARIANTS]
    for name in order:
        s = spans[spans.variant == name].span
        print(f"  {name:11s} {(s > 15).mean():5.0%}  {s.max():4.0f}")
    for half, short in ((0, False), (24, False), (0, True), (24, True)):
        print(f"\nwindow {f'+-{half} h' if half else 'one step'}{', short too' if short else ''}: "
              "right/wrong of 22/65 at each threshold")
        levels = (0.015, 0.020, 0.025, 0.030, 0.035, 0.040)
        print(" " * 14 + "".join(f"{t:8.3f}" for t in levels))
        for name in order:
            here = edges[edges.variant == name]
            cells = [tally(here, alive, half, t, short) for t in levels]
            print(f"  {name:12s}" + "".join(f"{f'{r}/{w}':>8s}" for r, w, _ in cells))
            best = max(range(len(levels)), key=lambda i: cells[i][0] / 22 - cells[i][1] / 65)
            print(f"      at {levels[best]:.3f}: {cells[best][2]}")


if __name__ == "__main__":
    {"graph": make, "score": report}[sys.argv[1]](Path(sys.argv[2]))
