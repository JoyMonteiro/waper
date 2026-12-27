"""Post hoc: at what gradient would the label join each of the 60 blind pairs, and what breaks the chain?

    PYTHONPATH=.:scripts python scripts/blind_pair_gaps.py OUTDIR

For each pair: the highest gradient threshold (m/s per km) at which a chain of ridge-trough links joins the two
packets, 0 if none does. Three graphs: ``label`` is the one voted on; ``through`` also lets the chain
pass through peaks that were not tracked for 24 h; ``split`` is ``through`` with every extremum as its own point
(no 3000 km clustering). ``nodes`` counts ridges and troughs of 20 m/s or more in each packet.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from blind_pairs import DATES, load
from probe_cosine_weight import config
from score_blind_pairs import YES
from split_then_merge import graphs, ingredients

from waper.tracking.packets.tracker import track_packets


def strongest(links: list, a, b) -> float:
    g = nx.Graph()
    g.add_nodes_from((a, b))
    for p, q, w in sorted(links, key=lambda e: -e[2]):
        g.add_edge(p, q)
        if nx.has_path(g, a, b):
            return w
    return 0.0


def day(job) -> pd.DataFrame:
    now, here, asked = job
    v = load(now)
    k = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    basins = track_packets(v, config("total")).basins.values[k]
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(m.lon, m.lat): m.packet for m in here.itertuples()}
    parts, links, nodes = ingredients(v.isel(time=k).copy()), {}, {}
    for name, size in (("label", 3000), ("split", 1)):
        _, g = graphs(parts, "chain", size)
        at = {n: owner(*d["coords"][:2]) for n, d in g.nodes(data=True)}
        # a tracked packet is its number; an untracked basin is "b17"; a point outside every basin is itself
        who = {n: number.get(o, f"b{o}" if o else f"n{n}") for n, o in at.items()}
        links[name] = [(who[a], who[b], w) for a, b, w in g.edges(data="weight") if who[a] != who[b]]
        nodes[name] = pd.Series(list(who.values())).value_counts()
    only = [e for e in links["label"] if not isinstance(e[0], str) and not isinstance(e[1], str)]
    return asked.assign(
        label=[strongest(only, q.a, q.b) for q in asked.itertuples()],
        through=[strongest(links["label"], q.a, q.b) for q in asked.itertuples()],
        split=[strongest(links["split"], q.a, q.b) for q in asked.itertuples()],
        nodes=[f"{nodes['label'].get(q.a, 0)},{nodes['label'].get(q.b, 0)}" for q in asked.itertuples()])


def main(out: Path) -> None:
    packets, picks = pd.read_csv(out / "packets.csv"), pd.read_csv(out / "picks.csv")
    jobs = [(now, packets[packets["map"] == f"{now:%Y-%m-%d}"], q) for now in DATES
            if len(q := picks[picks["map"] == f"{now:%Y-%m-%d}"])]
    with ProcessPoolExecutor(5) as workers:
        t = pd.concat(workers.map(day, jobs))
    t["joy"] = t.question.isin(YES)
    t.to_csv(out / "gaps.csv", index=False)
    if not ((t.label >= 0.03) == t.graph).all():
        raise ValueError("the label is not reproduced")
    print(t[t.joy | t.graph][["question", "map", "a", "b", "joy", "label", "through", "split", "nodes", "valley",
                              "km"]].round(3).to_string(index=False))
    weight = t.disputed.map({False: 274 / 30, True: 177 / 30})
    yes, no = t[t.joy], t[~t.joy]
    print("\nchance that a yes pair ranks above a no pair (piles weighted by size)")
    for c, sign in (("label", 1), ("through", 1), ("split", 1), ("valley", 1), ("km", -1)):
        d = sign * (yes[c].values[:, None] - no[c].values)
        w = weight[t.joy].values[:, None] * weight[~t.joy].values
        print(f"  {c:8s} {((d > 0) * w + 0.5 * (d == 0) * w).sum() / w.sum():.2f}")
    for c in ("label", "through", "split"):
        print(c, {x: f"{(yes[c] >= x).sum()}/{len(yes)} yes, {(no[c] >= x).sum()}/{len(no)} no"
                  for x in (0.03, 0.025, 0.02, 0.015, 0.01)})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
