"""Do graph, envelope and contours disagree where the wavetrain label is wrong? September and October 2024.

    JUDGE_MONTH=2024-09 PYTHONPATH=.:scripts python scripts/vote_triage.py votes OUTDIR GROUPS
    PYTHONPATH=.:scripts python scripts/vote_triage.py score OUTDIR [OUTDIR ...]

The votes and the pass mark are in ``datasets/experiments/2026-12-25-vote-triage.md``, written first.
GROUPS as in ``wavetrain_rule.py``. ``votes`` writes ``votes.csv``: one row per pair of packets on a map.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from compare_fields_april import km
from november_judgement import MONTH, load
from november_links import joined_at
from score_wavetrains import pairs
from split_then_merge import graphs, ingredients
from wavetrain_rule import HOURS, read

GRADIENT, VALLEY, SPAN = 0.030, 0.70, 15.0
VOTES = ["graph", "envelope", "contours"]


def votes(job) -> pd.DataFrame:
    k, v, basins, amplitude, here, known = job
    lat, lon = v.latitude.values, v.longitude.values

    def cell(x, y):
        return int(np.abs(lat - y).argmin()), int(np.abs((lon - x + 180) % 360 - 180).argmin())

    at = {n: (x, y) for n, x, y in here}
    number = {int(basins[cell(x, y)]): n for n, x, y in here}
    _, graph = graphs(ingredients(v), "chain", 3000)
    owner, long = {}, set()
    for n, d in graph.nodes(data=True):
        owner[n] = number.get(int(basins[cell(*d["coords"][:2])]))
        y = [e[0][1] for e in d["cluster_extrema"] if abs(e[2]) >= 20]
        if y and max(y) - min(y) > SPAN:
            long.add(n)
    strong, zero = nx.Graph(), nx.Graph()
    for g in (strong, zero):
        g.add_nodes_from(at)
    for a, b, w in graph.edges(data="weight"):
        if owner[a] and owner[b] and owner[a] != owner[b]:
            if w >= GRADIENT:
                strong.add_edge(owner[a], owner[b])
            if not {a, b} & long:
                zero.add_edge(owner[a], owner[b])
    rows = []
    for (a, b), same in pairs(known).items():
        p, q = cell(*at[a]), cell(*at[b])
        valley = joined_at(amplitude, p, q) / min(amplitude[p], amplitude[q])
        rows.append({"map": f"{MONTH}-{12 + k // 24}", "a": a, "b": b, "joy": bool(same),
                     "graph": nx.has_path(strong, a, b), "envelope": bool(valley >= VALLEY),
                     "contours": nx.has_path(zero, a, b), "valley": valley, "km": float(km(*at[a], *at[b]))})
    return pd.DataFrame(rows)


def make(out: Path, text: str) -> None:
    v = load()
    total = pd.read_pickle(out / "tracks.pkl")["total"]
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    jobs = []
    for k, (known, unsure) in zip(HOURS, read(text), strict=True):
        now = pd.Timestamp(v.time.values[k])
        here = rows[rows.time == now]
        if unsure or set(here.track) != set().union(*known):
            raise ValueError(f"step {k}: the map has {sorted(here.track)}")
        jobs.append((k, v.isel(time=k).copy(), total.basins.values[k], total.amplitude.sel(time=now).values,
                     list(zip(here.track, here.lon, here.lat, strict=True)), known))
    with ProcessPoolExecutor(3) as workers:
        pd.concat(workers.map(votes, jobs)).to_csv(out / "votes.csv", index=False)


def shuffled(table: pd.DataFrame, rng) -> int:
    """Errors in the disputed pile after the packets of each map are shuffled under the flags."""
    count = 0
    for _, g in table.groupby("map"):
        names = np.unique(g[["a", "b"]].values)
        i, j = np.searchsorted(names, g.a), np.searchsorted(names, g.b)
        flag = np.zeros((len(names), len(names)), dtype=bool)
        flag[i, j] = flag[j, i] = g.disputed
        order = rng.permutation(len(names))
        count += int((flag[order[i], order[j]] & g.error.values).sum())
    return count


def score(folders: list[Path]) -> None:
    t = pd.concat([pd.read_csv(f / "votes.csv") for f in folders], ignore_index=True)
    t["error"] = t.graph != t.joy
    t["disputed"] = t[VOTES].nunique(axis=1) > 1
    print(f"{len(t)} pairs, {t.joy.sum()} in one wavetrain, {t.error.sum()} errors of the label")
    for name in VOTES:
        print(f"  {name:9s} joins {t[name][t.joy].sum():2d} of {t.joy.sum()} right, "
              f"{t[name][~t.joy].sum():2d} of {(~t.joy).sum()} wrong")
    print("\nvotes (graph, envelope, contours): pairs, errors")
    print(t.groupby(VOTES).error.agg(["size", "sum"]).to_string())
    print("\nby pile and map")
    print(t.groupby(["map", "disputed"]).error.agg(["size", "sum"]).unstack(fill_value=0).to_string())
    for flag, g in t.groupby("disputed"):
        print(f"{'disputed' if flag else 'agreed'}: {len(g)} pairs, {g.error.sum()} errors ({g.error.mean():.1%})")
    size, caught = int(t.disputed.sum()), int(t.error[t.disputed].sum())
    nearest = int(t.sort_values("km").error.iloc[:size].sum())
    rng = np.random.default_rng(0)
    null = np.array([shuffled(t, rng) for _ in range(10_000)])
    print(f"\nerrors caught in {size} reviewed pairs: disputed {caught}, closest {nearest}, "
          f"shuffled {null.mean():.1f} (p = {(1 + (null >= caught).sum()) / 10_001:.4f})")
    agreed = t[~t.disputed]
    print(f"1. agreed pairs wrong: {agreed.error.mean():.1%} (at most 5%)")
    print(f"2. agreed share: {len(agreed) / len(t):.0%} (at least 50%)")
    print("\npost hoc: agreed pairs by label, then the same count with fewer votes")
    print(agreed.groupby("graph").error.agg(["size", "sum"]).to_string())
    print(t.groupby("graph").disputed.agg(["size", "sum"]).to_string())
    for keep in (["graph", "envelope"], ["graph", "contours"], VOTES):
        flag = t[keep].nunique(axis=1) > 1
        closest = int(t.sort_values("km").error.iloc[:flag.sum()].sum())
        joined = t[~flag & t.graph]
        print(f"  {' + '.join(keep):28s} disputed {flag.sum():2d}, errors caught {t.error[flag].sum():2d} "
              f"(closest {closest}); agreed wrong {t.error[~flag].mean():.1%}; agreed joins {len(joined)}, "
              f"wrong {joined.error.sum()}")
    print("errors left in the agreed pile:")
    print(agreed[agreed.error].drop(columns=["error", "disputed"]).round(2).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "votes":
        make(Path(sys.argv[2]), sys.argv[3])
    else:
        score([Path(x) for x in sys.argv[2:]])
