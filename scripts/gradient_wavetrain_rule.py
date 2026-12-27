"""Can the gradient of an edge replace the distance limits of the wavetrain rule? October 2024.

    PYTHONPATH=.:scripts python scripts/gradient_wavetrain_rule.py OUTDIR

An edge's weight is the difference in v between ridge and trough over their distance, times the zonal
fraction of its direction (m/s per km); ``edges.csv`` holds edges of 0.02 or more. Links are taken at
the hour itself, no time window. Post hoc, against Joy's grouping (22 pairs joined, 65 apart).
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import pandas as pd
from score_wavetrains import JOY, pairs


def tally(edges: pd.DataFrame) -> tuple[int, int, str]:
    right = wrong = 0
    shown = []
    for k, groups in JOY.items():
        joy = pairs(groups)
        g = nx.Graph()
        g.add_nodes_from(set().union(*groups))
        now = edges[edges.k == k]
        g.add_edges_from((a, b) for a, b in zip(now.a, now.b, strict=True) if a in g and b in g)
        found = sorted(nx.connected_components(g), key=min)
        rule = pairs(found)
        right += sum(joy[p] and rule[p] for p in joy)
        wrong += sum(not joy[p] and rule[p] for p in joy)
        shown.append("  ".join("-".join(map(str, sorted(c))) for c in found if len(c) > 1))
    return right, wrong, " | ".join(shown)


def main(out: Path) -> None:
    edges = pd.read_csv(out / "edges.csv")
    near = edges[(edges.dlon <= 45) & (edges.dlat <= 15)]
    print("threshold   gradient only            gradient and both limits")
    for t in (0.020, 0.0225, 0.025, 0.0275, 0.030, 0.035, 0.040, 0.050):
        a, b = tally(edges[edges.weight >= t]), tally(near[near.weight >= t])
        print(f"{t:.4f}   {a[0]:3d} right {a[1]:3d} wrong   {b[0]:3d} right {b[1]:3d} wrong   {a[2]}")
    print("\nedges at the three hours")
    here = edges[edges.k.isin(JOY)].copy()
    here["joy"] = [pairs(JOY[k]).get((a, b)) for k, a, b in zip(here.k, here.a, here.b, strict=True)]
    print(here[["k", "a", "b", "joy", "weight", "km", "dlon", "dlat"]].sort_values("weight").round(3)
          .to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
