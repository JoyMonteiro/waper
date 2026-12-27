"""What lies between packets that Joy joins and the frozen rule does not? September and October 2024.

    PYTHONPATH=.:scripts python scripts/wavetrain_gaps.py MONTH OUTDIR GROUPS

MONTH must equal JUDGE_MONTH. Post hoc, after ``wavetrain_rule.py`` was scored. For each pair of Joy's that the
rule misses it prints the widest path through the points of the graph: the chain of ridges and
troughs whose weakest gradient is largest, with the packet each point lies in ("-" for none, "u" for a
packet of less than 24 h). Then right and wrong joins when points outside the numbered packets may carry the
chain ("any point"), against the rule as it is ("packets only").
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
from november_judgement import MONTH, load
from score_wavetrains import pairs
from split_then_merge import graphs, ingredients
from wavetrain_rule import HOURS, read

LEVELS = (0.015, 0.020, 0.025, 0.030, 0.035)


def one(job):
    v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(x, y): n for n, x, y in here}
    parts, out = ingredients(v), {}
    for size in (1, 3000):
        _, graph = graphs(parts, "chain", size)
        g = nx.Graph()
        for n, d in graph.nodes(data=True):
            o = owner(*d["coords"][:2])
            g.add_node(n, packet=number.get(o, "u" if o else "-"), v=float(d["scalar"]),
                       at=(float(d["coords"][0]), float(d["coords"][1])))
        g.add_edges_from((a, b, {"w": float(w)}) for a, b, w in graph.edges(data="weight"))
        out[size] = g
    return set(number.values()), out


def groups(peaks, g, level, through):
    h = nx.Graph()
    h.add_nodes_from(("p", n) for n in peaks)
    for a, b, w in g.edges(data="w"):
        if w >= level:
            ends = [("p", g.nodes[n]["packet"]) if g.nodes[n]["packet"] in peaks else ("x", n) for n in (a, b)]
            if through or all(e[0] == "p" for e in ends):
                h.add_edge(*ends)
    found = [{n for kind, n in c if kind == "p"} for c in nx.connected_components(h)]
    return [c for c in found if c]


def widest(g, a, b):
    """The path from packet a to packet b whose smallest gradient is largest."""
    for level in sorted({w for *_, w in g.edges(data="w")}, reverse=True):
        h = nx.Graph([(p, q) for p, q, w in g.edges(data="w") if w >= level])
        for n, d in g.nodes(data=True):
            if n in h and d["packet"] in (a, b):
                h.add_edge(("packet", d["packet"]), n)
        if ("packet", a) in h and ("packet", b) in h and nx.has_path(h, ("packet", a), ("packet", b)):
            path = nx.shortest_path(h, ("packet", a), ("packet", b))[1:-1]
            return level, "  ".join(f"[{g.nodes[n]['packet']}] {g.nodes[n]['at'][0]:.0f}E {g.nodes[n]['at'][1]:.0f}N "
                                    f"{g.nodes[n]['v']:+.0f}" for n in path if n in g)
    return None, "no path"


def main(out: Path, text: str) -> None:
    joy, v = read(text), load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    jobs = [(v.isel(time=k).copy(), basins[k], list(zip(h.track, h.lon, h.lat, strict=True)))
            for k in HOURS for h in [rows[rows.time == pd.Timestamp(v.time.values[k])]]]
    with ProcessPoolExecutor(3) as workers:
        data = list(workers.map(one, jobs))
    print("pairs of Joy's that the frozen rule misses, widest path (every extremum a point)")
    for k, (known, _), (peaks, g) in zip(HOURS, joy, data, strict=True):
        rule = pairs(groups(peaks, g[1], 0.02, False))
        for p in [p for p, same in pairs(known).items() if same and not rule[p]]:
            level, path = widest(g[1], *p)
            print(f"  {12 + k // 24}th {p[0]}-{p[1]}: weakest link "
                  f"{'none' if level is None else f'{level:.3f}'}: {path}")
    print("\nright/wrong at each threshold" + "".join(f"{x:9.3f}" for x in LEVELS))
    for size, through in itertools.product((1, 3000), (False, True)):
        cells = []
        for level in LEVELS:
            right = wrong = 0
            for (known, _), (peaks, g) in zip(joy, data, strict=True):
                truth, rule = pairs(known), pairs(groups(peaks, g[size], level, through))
                right += sum(truth[p] and rule[p] for p in truth)
                wrong += sum(not truth[p] and rule[p] for p in truth)
            cells.append(f"{right}/{wrong}")
        name = ("no clustering" if size == 1 else "3000 km") + (", any point" if through else ", packets only")
        print(f"  {name:27s}" + "".join(f"{c:>9s}" for c in cells))


if __name__ == "__main__":
    if sys.argv[1] != MONTH:
        raise SystemExit("set JUDGE_MONTH to the month given")
    main(Path(sys.argv[2]), sys.argv[3])
