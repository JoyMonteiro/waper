"""Does the crest-trough graph link the November peaks that Joy reads as one wavetrain?

    PYTHONPATH=.:scripts python scripts/november_graph_links.py OUTDIR

OUTDIR holds the output of ``november_judgement.py track`` and ``november_links.py``. The rules are in
``datasets/experiments/2026-12-24-graph-links.md``, written before the first run.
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
from november_links import GROUPS
from probe_amplitude_ripple import default_config

from waper.identification import rwp_graph
from waper.interface.api import _identify_rwps

EDGES = (3e-5, 0.01, 0.015, 0.02, 0.025, 0.03)
KINDS = ("path", "edge", "component")
STATE: dict = {}


def prepare(out: str) -> None:
    basins = pd.read_pickle(Path(out) / "tracks.pkl")["total"].basins
    rows = pd.read_csv(Path(out) / "hours.csv", parse_dates=["time"])
    STATE.update(v=load(), basins=basins, rows=rows)


def links_at(k: int) -> list[dict]:
    v, rows = STATE["v"], STATE["rows"]
    lat, lon = v.latitude.values, v.longitude.values
    basins = STATE["basins"].values[k]

    def owner(x, y):
        gap = np.abs((lon - x + 180) % 360 - 180)
        return int(basins[np.abs(lat - y).argmin(), gap.argmin()])

    here = rows[rows.time == pd.Timestamp(v.time.values[k])]
    number = {owner(m.lon, m.lat): m.track for m in here.itertuples()}
    c = default_config()
    # the association graph does not depend on the edge threshold: build it once, prune it for each
    full = _identify_rwps(v.isel(time=k), dataclasses.replace(
        c, edge_pruning_threshold=max(EDGES))).association_graph
    strong = rwp_graph.prune_association_graph_nodes(full, scalar_threshold=c.node_pruning_threshold)
    out = []
    for threshold in EDGES:
        graph = rwp_graph.prune_association_graph_edges(
            strong, threshold, c.max_edge_weight, c.min_longitude_separation, c.max_aspect_ratio)
        out += joined_at_threshold(graph, rwp_graph.get_ranked_paths(
            graph, c.max_edge_weight, lat_gate=c.lat_gate), owner, number, threshold, k)
    return out


def joined_at_threshold(graph, paths, owner, number, threshold, k) -> list[dict]:
    peak = {n: number.get(owner(*graph.nodes[n]["coords"][:2]), 0) for n in graph.nodes}

    def pairs_in(sets):
        return {p for s in sets for p in itertools.combinations(sorted({peak[n] for n in s} - {0}), 2)}

    joined = {"path": pairs_in(paths), "edge": pairs_in(graph.edges),
              "component": pairs_in(nx.connected_components(graph))}
    has = set(peak.values())
    return [{"threshold": threshold, "k": k, "a": a, "b": b, "nodes": a in has and b in has,
             **{kind: (a, b) in joined[kind] for kind in KINDS}}
            for a, b in itertools.combinations(sorted(set(number.values()) & set(GROUPS)), 2)]


def score(table: pd.Series, same: pd.Series) -> tuple[float, float, float]:
    hit, false = table[same].mean(), table[~same].mean()
    return hit, false, 0.5 * (hit + 1 - false)


def chains(linked: pd.Series) -> str:
    g = nx.Graph()
    g.add_nodes_from(GROUPS)
    g.add_edges_from(linked[linked].index)
    return "  ".join("-".join(map(str, sorted(c))) for c in nx.connected_components(g))


def main(out: Path) -> None:
    with ProcessPoolExecutor(6, initializer=prepare, initargs=(str(out),)) as workers:
        table = pd.DataFrame(itertools.chain.from_iterable(
            workers.map(links_at, range(0, 168, 3), chunksize=2)))
    table.to_csv(out / "graph_links.csv", index=False)
    valley = pd.read_csv(out / "links.csv")
    near = valley.groupby(["a", "b"]).km.median()
    enough = table[table.threshold == 0.02].groupby(["a", "b"]).size() >= 4
    pairs = enough[enough].index
    same = pd.Series([GROUPS[a] == GROUPS[b] for a, b in pairs], index=pairs)
    close = near.reindex(pairs) <= 5000
    print(f"{same.sum()} pairs in one group, {(~same).sum()} in different groups; within 5000 km "
          f"{(same & close).sum()} and {(~same & close).sum()}")
    print("\nlinked in at least half of the shared hours: same, different, score | within 5000 km")
    for e in EDGES:
        share = table[table.threshold == e].groupby(["a", "b"])[list(KINDS)].mean().loc[pairs]
        for kind in KINDS:
            linked = share[kind] >= 0.5
            print(f"{e:7.5f} {kind:10s}", *(f"{x:.2f}" for x in score(linked, same)), "|",
                  *(f"{x:.2f}" for x in score(linked[close], same[close])), "|", chains(linked))
    for cut in (0.9, 0.8, 0.7, 0.6, 0.5):
        linked = (valley.assign(j=valley.valley >= cut).groupby(["a", "b"]).j.mean() >= 0.5).loc[pairs]
        print(f"valley under {1 - cut:.0%}  ", *(f"{x:.2f}" for x in score(linked, same)), "|",
              *(f"{x:.2f}" for x in score(linked[close], same[close])), "|", chains(linked))
    share = table[table.threshold == 0.02].groupby(["a", "b"])[["nodes", *KINDS]].mean().loc[pairs]
    print("\nshare of shared hours, edge threshold 0.02\n", share.assign(
        same=same, km=near, hours=3 * table[table.threshold == 0.02].groupby(["a", "b"]).size()
    ).sort_values(["same", "km"], ascending=[False, True]).round(2).to_string())

    day = table[(table.threshold == 0.02)].assign(day=12 + table.k // 24)
    day = day[[a in (4, 13) or b in (4, 13) for a, b in zip(day.a, day.b, strict=True)]]
    print("\nshare of shared hours joined by an edge, by day, edge threshold 0.02; pairs with 4 or 13\n",
          day.pivot_table(index=["a", "b"], columns="day", values="edge").round(2).dropna(
              how="all").pipe(lambda x: x[x.max(axis=1) > 0]).to_string(na_rep=""))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
