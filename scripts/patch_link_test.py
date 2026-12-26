"""Blind test of one frozen rule: links of at least 0.026 inside one patch of smoothed energy, against 0.030 alone.

    PYTHONPATH=.:scripts python scripts/patch_link_test.py check|rules|pick|draw OUTDIR

Rules, days and pass mark: ``datasets/experiments/2026-12-26-patch-link-test.md``, written before the first run.
``check`` reproduces the links of an old map; ``rules`` tracks five days around each new map and labels every pair
by both rules; ``pick`` draws the questions; ``draw`` makes one polar map per day. Only totals are printed.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from blind_pairs import draw_day, load
from pair_motion import FIGURES
from probe_cosine_weight import config
from smoothed_energy_patches import cell, kernel, patches, smooth
from split_then_merge import graphs, ingredients

from waper.tracking.packets.tracker import track_packets

OLD, NEW, WIDTH = 0.030, 0.026, 4200.0
DATES = sorted([pd.Timestamp(2024, m, d, 12) for m in range(4, 12) for d in (10, 20)]
               + [pd.Timestamp(2024, m, 15, 12) for m in range(4, 9)])
ASK = {"disagree": 36, "both join": 10, "both apart": 10}


def day(now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Packets at the map hour, and the strongest link and shared patch of every two of them."""
    v = load(now)
    result = track_packets(v, config("total"))
    seen = result.steps[~result.steps.coasted]
    life = seen.groupby("track_id").time.agg(lambda x: x.max() - x.min())
    here = seen[(seen.time == now) & seen.track_id.map(life >= pd.Timedelta("24h"))].sort_values("lon")
    name = f"{now:%Y-%m-%d}"
    here = pd.DataFrame({"map": name, "packet": np.arange(1, len(here) + 1),
                         "lon": here.lon.values, "lat": here.lat.values})
    k = int((now - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
    basins, lat, lon = result.basins.values[k], v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(m.lon, m.lat): m.packet for m in here.itertuples()}
    _, g = graphs(ingredients(v.isel(time=k).copy()), "chain", 3000)
    who = {n: number.get(owner(*d["coords"][:2])) for n, d in g.nodes(data=True)}
    best: dict[tuple, float] = {}
    for a, b, w in g.edges(data="weight"):
        if who[a] and who[b] and who[a] != who[b]:
            key = tuple(sorted((who[a], who[b])))
            best[key] = max(best.get(key, 0.0), w)
    saved = pd.read_pickle(FIGURES / f"2026-12-26-energy-handover/era5_{now.month:02d}.pkl")
    energy = saved["energy"][pd.DatetimeIndex(saved["times"]).get_loc(now)].astype(float)
    patch = dict(zip(here.packet, patches(smooth(energy, kernel(WIDTH)))[cell(here.lon, here.lat)], strict=True))

    def groups(weak, inside):
        graph = nx.Graph()
        graph.add_nodes_from(here.packet)
        graph.add_edges_from(p for p, w in best.items() if w >= weak and (not inside or patch[p[0]] == patch[p[1]]))
        return {n: i for i, c in enumerate(nx.connected_components(graph)) for n in c}

    old, new, plain = groups(OLD, False), groups(NEW, True), groups(NEW, False)
    rows = [(name, a, b, best.get((a, b), 0.0), patch[a] == patch[b], old[a] == old[b], new[a] == new[b],
             plain[a] == plain[b]) for a, b in combinations(here.packet, 2)]
    return here, pd.DataFrame(rows, columns=["map", "a", "b", "weight", "patch", "old", "new", "plain"])


def check(out: Path) -> None:
    """An old map must give the links and packets saved on 26 December."""
    now, before = pd.Timestamp("2024-05-05T12"), FIGURES / "2026-12-25-blind-pairs"
    here, pairs = day(now)
    packets, links = pd.read_csv(before / "packets.csv"), pd.read_csv(before / "links/2024-05-05.csv")
    packets, links = packets[packets["map"] == "2024-05-05"], links[links.hour == 0]
    ours = pairs[pairs.weight > 0].set_index(["a", "b"]).weight.sort_index()
    theirs = links.set_index(["a", "b"]).weight.sort_index()
    print("same packets:", np.allclose(here[["lon", "lat"]], packets[["lon", "lat"]]),
          " same links:", ours.index.equals(theirs.index) and np.allclose(ours, theirs))
    print("only new, only old joins:", (pairs.new & ~pairs.old).sum(), (pairs.old & ~pairs.new).sum())


def rules(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as workers:
        packets, pairs = zip(*workers.map(day, DATES), strict=True)
    pd.concat(packets).to_csv(out / "packets.csv", index=False)
    pd.concat(pairs).to_csv(out / "pairs.csv", index=False)
    print("packets on each map:", pd.concat(packets).groupby("map").size().to_dict())


def pick(out: Path) -> None:
    if (out / "picks.csv").exists():
        raise FileExistsError("the sample is already drawn")
    pairs = pd.read_csv(out / "pairs.csv")
    pairs["pile"] = np.select([pairs.old != pairs.new, pairs.old], ["disagree", "both join"], "both apart")
    rng = np.random.default_rng(20261227)
    chosen = [pairs[pairs.pile == p].sample(min(n, (pairs.pile == p).sum()), random_state=rng)
              for p, n in ASK.items()]
    picks = pd.concat(chosen).sample(frac=1, random_state=rng).sort_values("map", kind="stable")
    picks.insert(0, "question", np.arange(1, len(picks) + 1))
    picks.to_csv(out / "picks.csv", index=False)
    print(f"{len(pairs)} pairs:", pairs.pile.value_counts().to_dict(), " asked:", len(picks))


def draw(out: Path) -> None:
    packets, picks = pd.read_csv(out / "packets.csv"), pd.read_csv(out / "picks.csv")
    jobs = [(now, packets[packets["map"] == f"{now:%Y-%m-%d}"], q, out) for now in DATES
            if len(q := picks[picks["map"] == f"{now:%Y-%m-%d}"][["question", "a", "b"]])]
    with ProcessPoolExecutor(5) as workers:
        list(workers.map(draw_day, jobs))
    for now, _, q, _ in jobs:
        print(f"{now:%d %b}: " + ", ".join(f"Q{x.question} {x.a}-{x.b}" for x in q.itertuples()))


if __name__ == "__main__":
    {"check": check, "rules": rules, "pick": pick, "draw": draw}[sys.argv[1]](Path(sys.argv[2]))
