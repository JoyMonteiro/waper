"""Post hoc: which pairs does the smoothed-energy patch join wrongly, and does it add to the link?

    PYTHONPATH=.:scripts python scripts/smoothed_energy_why.py OUTDIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from link_memory import maps
from pair_motion import FIGURES
from smoothed_energy_patches import LAT, LON, cell, distance, kernel, patches, smooth

BLIND = FIGURES / "2026-12-25-blind-pairs"


def main(out: Path) -> None:
    pairs = pd.read_csv(out / "pairs.csv")
    joy = pairs.joy.values.astype(bool)
    links = pd.concat([pd.read_csv(f) for f in sorted((BLIND / "links").glob("*.csv"))])
    links = links[links.hour == 0]
    place, label, sizes = {}, {w: {} for w in (2000, 2500, 3000, 4200)}, {w: [] for w in (2000, 2500, 3000, 4200)}
    saved = {}
    for now, here, _ in maps(BLIND):
        if now.month not in saved:
            d = pd.read_pickle(FIGURES / f"2026-12-26-energy-handover/era5_{now.month:02d}.pkl")
            saved[now.month] = d["energy"].astype(float), pd.DatetimeIndex(d["times"])
        energy, times = saved[now.month]
        for w in label:
            p = patches(smooth(energy[times.get_loc(now)], kernel(w)))
            for q, x, y, g in zip(here.packet, here.lon, here.lat, p[cell(here.lon, here.lat)], strict=True):
                label[w][f"{now:%Y-%m-%d}", q], place[f"{now:%Y-%m-%d}", q] = g, (x, y)
            row = np.abs(LAT - 47.5).argmin()
            sizes[w].append(len(np.unique(p[row])))
    print("patches crossed by 47.5N, mean per map, and mean length (km):")
    for w, n in sizes.items():
        print(f"  {w} km: {np.mean(n):.1f}, {LON.size * 2.5 * 111.195 * np.cos(np.deg2rad(47.5)) / np.mean(n):.0f}")

    a = np.array([place[m, i] for m, i in zip(pairs["map"], pairs.a, strict=True)])
    b = np.array([place[m, i] for m, i in zip(pairs["map"], pairs.b, strict=True)])
    pairs["km"], pairs["dlat"] = distance(*a.T, *b.T), np.abs(a[:, 1] - b[:, 1])
    pairs["south"] = np.minimum(a[:, 1], b[:, 1])
    pairs["kind"] = np.select([joy & pairs.patch, joy, pairs.patch], ["right join", "missed", "wrong join"], "right apart")
    print("\n4200 km patch, medians:\n" + pairs.groupby("kind")[["km", "dlat", "south"]].median().round(0).to_string())
    print("pairs apart by more than 10 degrees of latitude: "
          + ", ".join(f"{k} {(g.dlat > 10).mean():.0%}" for k, g in pairs.groupby("kind")))

    def joined(weak, width=None):
        g = nx.Graph()
        for m, i, j, w in links[["map", "a", "b", "weight"]].itertuples(index=False):
            if w >= weak and (width is None or label[width][m, i] == label[width][m, j]):
                g.add_edge((m, i), (m, j))
        part = {n: i for i, c in enumerate(nx.connected_components(g)) for n in c}
        return np.array([part.get((m, i), -1) == part.get((m, j), -2)
                         for m, i, j in pairs[["map", "a", "b"]].itertuples(index=False)])

    assert (joined(0.030) == pairs.graph).all()
    blind = (pairs["set"] == "blind").values
    print("\nright/wrong (all, earlier, blind): link of at least this gradient, alone or only inside one patch")
    for weak in (0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.015):
        cells = []
        for width in (None, *label):
            on = joined(weak, width)
            cells.append(" ".join(f"{(on & joy & s).sum():2d}/{(on & ~joy & s).sum():2d}" for s in (joy | ~joy, ~blind, blind)))
        print(f"  {weak:.3f}  " + " | ".join(cells))
    print("  columns: alone, " + ", ".join(f"{w} km" for w in label))

    # is it the energy of that hour, or would any patches of this size do? The same cut with other days' patches
    def chained(edges):
        g = nx.Graph(edges)
        part = {n: i for i, c in enumerate(nx.connected_components(g)) for n in c}
        return np.array([part.get((m, i), -1) == part.get((m, j), -2)
                         for m, i, j in pairs[["map", "a", "b"]].itertuples(index=False)])

    rng, k, other = np.random.default_rng(20261226), kernel(4200), {}
    for now, here, _ in maps(BLIND):
        energy, times = saved[now.month]
        days = [now + pd.Timedelta(days=d) for d in (*range(-25, -4), *range(5, 26))]
        other[f"{now:%Y-%m-%d}"] = [
            dict(zip(here.packet, patches(smooth(energy[times.get_loc(t)], k))[cell(here.lon, here.lat)], strict=True))
            for t in days if t in times]
    print("\nlink inside one 4200 km patch; same with other days' patches (1000 draws); link shorter than a limit")
    for weak in (0.026, 0.020, 0.015):
        near = links[links.weight >= weak]
        edges = [((m, i), (m, j)) for m, i, j in near[["map", "a", "b"]].itertuples(index=False)]
        on = joined(weak, 4200)
        right, wrong = (on & joy).sum(), (on & ~joy).sum()
        draws = []
        for _ in range(1000):
            pick = {m: days[rng.integers(len(days))] for m, days in other.items()}
            x = chained([(p, q) for p, q in edges if pick[p[0]][p[1]] == pick[q[0]][q[1]]])
            draws.append(((x & joy).sum(), (x & ~joy).sum()))
        d = np.array(draws)
        print(f"  {weak:.3f}: {right}/{wrong}; other days mean {d[:, 0].mean():.1f}/{d[:, 1].mean():.1f}, "
              f"as good on both counts {((d[:, 0] >= right) & (d[:, 1] <= wrong)).mean():.3f}")
        limits = []
        for limit in range(3000, 6001, 500):
            x = chained([(p, q) for p, q in edges if distance(*place[p], *place[q]) < limit])
            limits.append(f"{limit}: {(x & joy).sum()}/{(x & ~joy).sum()}")
        print("         shorter than km  " + "  ".join(limits))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
