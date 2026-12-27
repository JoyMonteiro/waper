"""Do packets that Joy puts in one wavetrain share one patch of energy smoothed over a wavelength?

    PYTHONPATH=.:scripts python scripts/smoothed_energy_patches.py marks|passes OUTDIR

Rule and pass marks: ``datasets/experiments/2026-12-26-wavelength-smoothing.md``, written before the first run.
Reads the energy saved by ``energy_links.py era5`` and the 182 pairs of ``pair_motion.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from energy_links import COS, LAT, LON
from link_memory import maps
from pair_motion import FIGURES

WIDTH = 4200.0  # km, full width at half maximum
WIDTHS = (1500, 2000, 2500, 3000, 3500, 4200, 5000, 6000, 8000)
RADIUS = 6371.0


def distance(lon, lat, lon2, lat2):
    a, b = np.deg2rad(lat), np.deg2rad(lat2)
    c = np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(np.deg2rad(np.subtract(lon, lon2)))
    return RADIUS * np.arccos(np.clip(c, -1, 1))


def kernel(width: float) -> np.ndarray:
    """Weights (latitude, source latitude, Fourier mode) of the area-weighted Gaussian, normalised in the domain."""
    d = distance(0.0, LAT[:, None, None], LON[None, None], LAT[None, :, None])
    w = np.exp(-4 * np.log(2) * (d / width) ** 2) * COS[None, :, None]
    return np.fft.rfft(w / w.sum((1, 2), keepdims=True), axis=-1)


def smooth(energy: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.fft.irfft(np.einsum("ijm,jm->im", k, np.fft.rfft(energy, axis=-1)), LON.size, axis=-1)


def patches(e: np.ndarray) -> np.ndarray:
    """Flat index of the maximum reached by going uphill from every cell."""
    padded = np.pad(np.pad(e, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)), constant_values=-np.inf)
    i, j = np.indices(e.shape)
    around = [(di, dj) for di in (0, -1, 1) for dj in (0, -1, 1)]
    best = np.stack([padded[1 + i + di, 1 + j + dj] for di, dj in around]).argmax(0)
    di, dj = np.array(around)[best].transpose(2, 0, 1)
    up = ((i + di) * LON.size + (j + dj) % LON.size).ravel()
    while (up[up] != up).any():
        up = up[up]
    return up.reshape(e.shape)


def cell(lon, lat):
    row = np.clip(np.rint((LAT[0] - np.asarray(lat)) / 2.5).astype(int), 0, LAT.size - 1)
    return row, np.rint(np.asarray(lon) / 2.5).astype(int) % LON.size


def passes(e: np.ndarray, tops: np.ndarray) -> np.ndarray:
    """Highest pass between every two maxima, as a fraction of the lower maximum."""
    g, n = nx.Graph(), LON.size
    for i in range(LAT.size):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if i + di < LAT.size:
                    k = (j + dj) % n
                    g.add_edge(i * n + j, (i + di) * n + k, height=min(e[i, j], e[i + di, k]))
    tree, flat = nx.maximum_spanning_tree(g, weight="height"), e.ravel()
    out = np.ones((len(tops), len(tops)))
    for a in range(len(tops)):
        for b in range(a):
            if tops[a] != tops[b]:
                way = nx.shortest_path(tree, tops[a], tops[b])
                out[a, b] = out[b, a] = flat[way].min() / min(flat[tops[a]], flat[tops[b]])
    return out


def groups(joined: np.ndarray) -> np.ndarray:
    """Group number of each packet when joined packets are chained."""
    part = np.empty(len(joined), dtype=int)
    for i, c in enumerate(nx.connected_components(nx.from_numpy_array(joined))):
        part[list(c)] = i
    return part


def main(what: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(FIGURES / "2026-12-25-blind-pairs/motion_pairs.csv")
    joy, blind = pairs.joy.values.astype(bool), (pairs["set"] == "blind").values
    saved, cases = {}, []
    for now, here, _ in maps(FIGURES / "2026-12-25-blind-pairs"):
        if now.month not in saved:
            data = pd.read_pickle(FIGURES / f"2026-12-26-energy-handover/era5_{now.month:02d}.pkl")
            saved[now.month] = data["energy"].astype(float), pd.DatetimeIndex(data["times"])
        cases.append((f"{now:%Y-%m-%d}", now, here.reset_index(drop=True)))

    def judge(label) -> np.ndarray:
        """Whether each pair is joined, given a function from a case to the group of each of its packets."""
        part = {(name, p): g for name, now, here in cases
                for p, g in zip(here.packet, label(now, here), strict=True)}
        return np.array([part[m, a] == part[m, b] for m, a, b in pairs[["map", "a", "b"]].itertuples(index=False)])

    def count(on):
        return int((on & joy).sum()), int((on & ~joy).sum())

    def line(name, on):
        print(f"  {name:22s} " + "   ".join("{:2d}/{:3d}".format(*count(on & s)) for s in (joy | ~joy, ~blind, blind)))

    def field(now, shift=0):
        energy, times = saved[now.month]
        return energy[times.get_loc(now + pd.Timedelta(days=shift))]

    def by_patch(k):
        return lambda now, here: patches(smooth(field(now), k))[cell(here.lon, here.lat)]

    def nearer(limit):
        def label(now, here):
            x, y = here.lon.values, here.lat.values
            return groups(distance(x[:, None], y[:, None], x[None], y[None]) < limit)
        return label

    if what == "passes":
        print("exploration: maxima also joined when the pass is at least this fraction of the lower one")
        for w in (1500, 2000, 3000, 4200):
            k, ratio = kernel(w), {}
            for name, now, here in cases:
                e = smooth(field(now), k)
                ratio[name] = passes(e, patches(e)[cell(here.lon, here.lat)])
            for f in (0.95, 0.9, 0.8, 0.7, 0.6):
                line(f"{w} km, {f:.2f}", judge(lambda now, here, r=ratio, f=f: groups(r[f"{now:%Y-%m-%d}"] >= f)))
        return
    print(f"right/wrong joins: all ({joy.sum()} yes, {(~joy).sum()} no), earlier, blind")
    line("link rule", pairs.graph.values.astype(bool))
    main_on = judge(by_patch(kernel(WIDTH)))
    print("one patch of smoothed energy, by width in km")
    for w in WIDTHS:
        line(f"{w}{' (main)' if w == WIDTH else ''}", judge(by_patch(kernel(w))))
    print("packets chained when nearer than, km")
    near = {d: judge(nearer(d)) for d in range(1000, 8001, 250)}
    for d in range(1500, 8001, 500):
        line(str(d), near[d])
    right, wrong = count(main_on)
    fair = max((count(on)[0], d) for d, on in near.items() if count(on)[1] <= wrong)

    k, rng, chance = kernel(WIDTH), np.random.default_rng(20261226), []
    others = {}  # the same packets on the energy of every other day
    for name, now, here in cases:
        days = [d for d in (*range(-25, -4), *range(5, 26)) if now + pd.Timedelta(days=d) in saved[now.month][1]]
        others[name] = [patches(smooth(field(now, d), k))[cell(here.lon, here.lat)] for d in days]
    for _ in range(1000):
        r, w = count(judge(lambda now, here: rng.choice(others[f"{now:%Y-%m-%d}"])))
        chance.append((r, w, r / joy.sum() - w / (~joy).sum()))
    chance = np.array(chance)
    skill, bar = right / joy.sum() - wrong / (~joy).sum(), np.percentile(chance[:, 2], 97.5)
    print(f"\nM1 {right} right, {wrong} wrong; link rule 22, 8: {right >= 22 and wrong <= 8 and (right, wrong) != (22, 8)}")
    print(f"M2 {right} right; distance alone {fair[0]} (at {fair[1]} km): {right > fair[0]}")
    print(f"M3 right share - wrong share {skill:.2f}; other days mean {chance[:, 2].mean():.2f}, 97.5% {bar:.2f} "
          f"(mean {chance[:, 0].mean():.1f} right, {chance[:, 1].mean():.1f} wrong): {skill > bar}")

    pairs.assign(patch=main_on).to_csv(out / "pairs.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
