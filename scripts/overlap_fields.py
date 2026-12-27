"""Overlap linking on the monogenic envelope, against the zonal one; and can a higher level mend the breaks?

    PYTHONPATH=.:scripts python scripts/overlap_fields.py knee|zoo|scenes|robust|real OUTDIR [--jobs N] [--km D]

The linkers are those of ``candidate_tracks.py``. The marks are in ``datasets/experiments/2026-12-26-overlap-monogenic.md``, written first.
"""

from __future__ import annotations

import argparse
import dataclasses
from functools import cache
from pathlib import Path

import candidate_tracks as ct
import numpy as np
import pandas as pd

from waper.evaluation.matching import match, scored_rows
from waper.evaluation.metrics import pool, score
from waper.tracking.packets import linking, tracker


@cache
def arms(km: float) -> dict[str, ct.Arm]:
    def mono(arm):
        c = dataclasses.replace(arm.base.waper_config, amplitude_field="monogenic")
        return dataclasses.replace(arm, base=dataclasses.replace(arm.base, waper_config=c))
    return {"zonal, position": ct.Arm("position"), "zonal, single": ct.Arm("single"), "monogenic, position": mono(ct.Arm("position")),
            "monogenic, single": mono(ct.Arm("single")), "monogenic, many": mono(ct.Arm("many", km))}


def count(month: str) -> list[int]:
    held = {}

    def keep(*args):
        held["args"] = args
        return linking.link(*args)
    tracker.link = keep
    try:
        arms(1000.0)["monogenic, position"].tracks(ct.load(month))
    finally:
        tracker.link = ct.link
    return [ct.many(*held["args"], km=float(d), window=ct.WINDOW).steps.track_id.nunique() for d in ct.KMS]


def knee(out: Path, jobs: int, km: float) -> None:
    n = np.sum(list(ct.each(count, ct.MONTHS, jobs).values()), axis=0)
    below = 1 - ct.KMS / ct.KMS[-1] - (n - n[-1]) / (n[0] - n[-1])
    print(pd.DataFrame({"km": ct.KMS, "tracks": n, "below line": below.round(3)}).to_string(index=False))
    print(f"knee at {ct.KMS[np.argmax(below)]} km")


def pieces(truth, tracks) -> dict[str, int]:
    """Of the packets followed by several tracks, those whose tracks are all connected by recorded splits and mergers;
    of the splits and mergers between two tracks that each follow a packet, those between different packets."""
    pairs = match(truth, tracks).pairs
    pairs = pairs[pairs.scored]
    root = {t: t for t in tracks.steps.track_id.unique()}

    def find(t):
        while root[t] != t:
            t = root[t]
        return t
    links = [(a, b) for a, b in zip(tracks.events.track_id, tracks.events.other_track_id, strict=True) if a in root and b in root]
    for a, b in links:
        root[find(a)] = find(b)
    mine = pairs.groupby("packet_id").track_id.unique()
    broken = [t for t in mine if len(t) > 1]
    follows = pairs.groupby("track_id").packet_id.agg(lambda p: p.value_counts().idxmax()).to_dict()
    judged = [(follows[a], follows[b]) for a, b in links if a in follows and b in follows]
    whole = [len({find(t) for t in ts}) == 1 for ts in broken]
    return {"packets": len(mine), "broken": len(broken), "connected": sum(whole), "links": len(judged), "wrong links": sum(p != q for p, q in judged)}


def one_seed(task):
    from waper.synthetic.scenarios import random_scene

    seed, arm = task
    scene = random_scene(seed)
    out = arm.run(scene.v)
    need = scene.truth.packets[scored_rows(scene.truth)].groupby("packet_id").size()
    pairs = match(scene.truth, out).pairs
    best = pairs[pairs.scored].groupby(["packet_id", "track_id"]).size().groupby("packet_id").max()
    share, tilt = (best / need).reindex(need.index).fillna(0.0), scene.meta.get("tilts", {})
    return score(scene.truth, out), pieces(scene.truth, out), [(float(tilt.get(str(p), 0.0)), float(share[p])) for p in need.index]


def zoo(out: Path, jobs: int, km: float) -> None:
    done = ct.each(one_seed, [(s, a) for a in arms(km).values() for s in range(100)], jobs, 5)
    got = {n: [done[s, a] for s in range(100)] for n, a in arms(km).items()}
    pd.to_pickle(got, out / "zoo.pkl")
    rows, level, found = {}, {}, {}
    for n, g in got.items():
        z = pool([s for s, _, _ in g])
        p = np.array([x for _, _, t in g for x in t])
        rows[n] = {"IDF1": z["idf1"], "POD": z["track_pod"], "FAR": z["track_far"], "surplus": z["fragmentation"], "missed": z["n_missed"], "weld": z["weld_rate"]}
        found[n] = p[:, 1] >= 0.5
        lean = np.abs(p[:, 0]) >= 20
        rows[n] |= {f"found, tilt < 20 ({(~lean).sum()})": found[n][~lean].mean(), f"tilt >= 20 ({lean.sum()})": found[n][lean].mean()}
        level[n] = pd.DataFrame([x for _, x, _ in g]).sum()
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(pd.DataFrame(level).T.assign(**{"connected share": lambda d: (d.connected / d.broken).round(2), "wrong share": lambda d: (d["wrong links"] / d.links).round(2)}).to_string())
    seed = np.array([i for i, (_, _, t) in enumerate(got["zonal, single"]) for _ in t])
    draws = np.random.default_rng(0).integers(0, 100, (1000, 100))
    where = [np.flatnonzero(lean & (seed == i)) for i in range(100)]
    for a, b in (("monogenic, single", "zonal, single"), ("monogenic, many", "zonal, single"), ("monogenic, single", "monogenic, position"), ("monogenic, many", "monogenic, single")):
        d = np.percentile([pool([got[a][i][0] for i in x])["idf1"] - pool([got[b][i][0] for i in x])["idf1"] for x in draws], [2.5, 97.5]).round(3)
        diff = found[a].astype(float) - found[b]
        t = np.percentile([diff[np.concatenate([where[i] for i in x])].mean() for x in draws], [2.5, 97.5]).round(3)
        print(f"{a} minus {b}, 95%: IDF1 {d[0]} to {d[1]}, tilted packets found {t[0]} to {t[1]}")


def seams(task) -> list[dict]:
    """Post hoc: every packet with several tracks: is it connected by links between its own tracks, and what separates its pieces?"""
    from waper.synthetic.scenarios import random_scene
    from waper.tracking.packets.linking import great_circle_km

    seed, arm = task
    scene = random_scene(seed)
    out = arm.run(scene.v)
    pairs = match(scene.truth, out).pairs
    pairs = pairs[pairs.scored]
    links = {frozenset(x) for x in zip(out.events.track_id, out.events.other_track_id, strict=True)}
    follows = pairs.groupby("track_id").packet_id.agg(lambda p: p.value_counts().idxmax()).to_dict()
    steps, rows = {i: g.sort_values("time") for i, g in out.steps.groupby("track_id")}, []
    for packet, mine in pairs.groupby("packet_id"):
        tracks = list(mine.track_id.unique())
        if len(tracks) < 2:
            continue
        own = [t for t in tracks if follows[t] == packet]
        reached, more = {tracks[0]}, True
        while more:
            new = {t for t in tracks if t not in reached and any(frozenset((t, q)) in links for q in reached)}
            reached, more = reached | new, bool(new)
        first = sorted(tracks, key=lambda t: mine[mine.track_id == t].time.min())
        a, b = steps[first[0]], steps[first[1]]
        gap = (b.time.iloc[0] - a.time.iloc[-1]) / pd.Timedelta("1h")
        together = a.merge(b, on="time")
        km = great_circle_km(a.lon.iloc[-1], a.lat.iloc[-1], b.lon.iloc[0], b.lat.iloc[0]) if gap > 0 else (
            great_circle_km(together.lon_x, together.lat_x, together.lon_y, together.lat_y).median() if len(together) else np.nan)
        rows.append({"linked": len(reached) == len(tracks), "belongs elsewhere": len(own) < 2, "gap": gap, "km": float(km)})
    return rows


def why(out: Path, jobs: int, km: float) -> None:
    names = ("zonal, position", "zonal, single", "monogenic, single")
    done = ct.each(seams, [(s, arms(km)[n]) for n in names for s in range(100)], jobs, 5)
    for n in names:
        d = pd.DataFrame([r for s in range(100) for r in done[s, arms(km)[n]]])
        print(f"{n}: {len(d)} packets with several tracks; linked by their own tracks {d.linked.sum()}")
        for name, part in (("linked", d[d.linked]), ("not linked", d[~d.linked])):
            print(f"   {name}: {len(part)}; second track is really another packet's {part['belongs elsewhere'].sum()}; pieces coexist {(part.gap <= 0).sum()} "
                  f"(median {part.km[part.gap <= 0].median():.0f} km apart); one after the other {(part.gap > 0).sum()} (median {part.gap[part.gap > 0].median():.0f} h, {part.km[part.gap > 0].median():.0f} km)")


def scenes(out: Path, jobs: int, km: float) -> None:
    ct.arms = lambda *_: {n: a for n, a in arms(km).items() if n.startswith("mono")}
    ct.scenes(out, jobs, km, km)


def robust(out: Path, jobs: int, km: float) -> None:
    ct.arms = lambda *_: {n: a for n, a in arms(km).items() if n.startswith("mono")}
    ct.robust(out, jobs, km, km)


def real(out: Path, jobs: int, km: float) -> None:
    ct.arms = lambda *_: {n: a for n, a in arms(km).items() if n.startswith("mono")}
    ct.real(out, jobs, km, km)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("knee", "zoo", "scenes", "robust", "real", "why"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--km", type=float, default=1000.0)
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.what](args.out, args.jobs, args.km)


if __name__ == "__main__":
    main()
