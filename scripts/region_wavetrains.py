"""Wavetrains from a graph of ridge and trough tracks, on the synthetic scenes.

    PYTHONPATH=.:scripts python scripts/region_wavetrains.py check | test {main,others} RMS OUTDIR

Test 2 of superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md. Rules and marks:
datasets/experiments/2026-12-26-region-wavetrains.md.

Track    : ``follow_regions.follow`` without vectors, across at most one missing hour.
Link     : for a ridge and a trough region that touch, WAPER's gradient at that hour, (ridge top - trough top)
           / distance x east-west share of the direction; summed over the 49 hours within 24 h, divided by 49.
Wavetrain: tracks alive at an hour and joined by a chain of links of at least the threshold.
Identity : it is the same wavetrain an hour later if each of the two holds more than half of the other's
           energy (v2 times area, over the regions of the tracks).
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from follow_regions import follow
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from waper.evaluation.matching import great_circle_km

HALF, CARRY = 24, 2  # hours either side; carry of 2 h bridges one missing hour
THRESHOLDS = np.round(np.arange(0.004, 0.0401, 0.002), 3)  # m/s per km
CHANGES = np.arange(8.0, 80.1, 4.0)  # m/s, for the variant that does not divide by distance
SCENES = [f"S0{n}/default" for n in range(1, 7)] + [
    f"S07/{v}" for v in ("depth_0", *(f"depth_0.4_seed_{s}" for s in (0, 1, 2)),
                         *(f"depth_0.6_seed_{s}" for s in (13, 25, 31)),
                         *(f"depth_0.8_seed_{s}" for s in (25, 31, 63)))] + [
    f"S13/sep_{s}_valley_{d}" for s in ("1.5", "2", "3") for d in (50, 75, 90)]


def prepare(v, lat, lon):
    """Tracks with their energy and position by hour, and hourly link strengths by pair of tracks."""
    maps, tables, tracks = follow(v, lat, None, CARRY)
    cos = np.clip(np.cos(np.deg2rad(lat)), 0.01, None)
    hours, count = len(v), max(t.max() for t in tracks if len(t)) + 1
    # energy, energy x cos lon, energy x sin lon, energy x lat; longitude and latitude of the maximum, top
    sums, tops = np.zeros((4, hours, count)), np.full((3, hours, count), np.nan)
    turn = np.exp(1j * np.deg2rad(lon))
    rows = []
    for k, (x, label, table, now) in enumerate(zip(v, maps, tables, tracks, strict=True)):
        ok = label >= 0
        energy = x**2 * cos[:, None]
        for n, weight in enumerate((energy, energy * turn.real, energy * turn.imag, energy * lat[:, None])):
            sums[n, k, now] = np.bincount(label[ok], weights=weight[ok], minlength=len(now))
        where = lon[table[:, 2].astype(int)]
        tops[:, k, now] = where, table[:, 1], table[:, 3]
        # regions of opposite sign that touch
        touch = [(label[:-1], label[1:]), (label, np.roll(label, -1, 1))]
        a = np.concatenate([p.ravel() for p, _ in touch])
        b = np.concatenate([q.ravel() for _, q in touch])
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok], b[ok]
        ok = table[a, 0] != table[b, 0]
        pair = np.unique(np.sort(np.c_[a[ok], b[ok]], 1), axis=0)
        if not len(pair):
            continue
        a, b = pair.T
        km = great_circle_km(where[a], table[a, 1], where[b], table[b, 1])
        dlon = np.abs((where[a] - where[b] + 180) % 360 - 180)
        dlat = np.abs(table[a, 1] - table[b, 1])
        change = (table[a, 3] + table[b, 3]) * dlon / np.hypot(dlon, dlat)
        t = np.sort(np.c_[now[a], now[b]], 1)
        rows.append(np.c_[t, np.full(len(a), k), change / km, change])
    rows = np.concatenate(rows)
    pairs, index = np.unique(rows[:, :2].astype(int), axis=0, return_inverse=True)
    hourly = np.zeros((2, len(pairs), hours))
    hourly[:, index.ravel(), rows[:, 2].astype(int)] = rows[:, 3:].T
    seen = sums[0] > 0
    first, last = seen.argmax(0), hours - 1 - seen[::-1].argmax(0)
    return {"sums": sums, "tops": tops, "pairs": pairs, "hourly": hourly, "first": first, "last": last}


def averaged(hourly, half):
    """Sum over the hours within ``half`` of each hour, divided by all 2 half + 1."""
    total = np.pad(np.cumsum(hourly, 1), ((0, 0), (1, 0)))
    n = hourly.shape[1]
    lo, hi = np.clip(np.arange(n) - half, 0, n), np.clip(np.arange(n) + half + 1, 0, n)
    return (total[:, hi] - total[:, lo]) / (2 * half + 1)


def held_by(group, energy, n):
    """Energy of every wavetrain."""
    ok = group >= 0
    return np.bincount(group[ok], energy[ok], n)


def wavetrains(p, strength, threshold):
    """One row per wavetrain and hour, for the hours whose window lies inside the record."""
    count, hours = p["sums"].shape[2], p["sums"].shape[1]
    out, before, number, total = [], None, np.empty(0, int), 0
    linked = np.flatnonzero((strength >= threshold).any(1))  # the other pairs never matter
    strength, pairs = strength[linked], p["pairs"][linked]
    for k in range(HALF, hours - HALF):
        i, j = pairs[strength[:, k] >= threshold].T
        ok = (p["first"][i] <= k) & (k <= p["last"][i]) & (p["first"][j] <= k) & (k <= p["last"][j])
        nodes, ends = np.unique(np.r_[i[ok], j[ok]], return_inverse=True)
        i, j = np.split(ends, 2)
        size = len(nodes)
        n, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (size, size)), directed=False)
        group = np.full(count, -1)
        group[nodes] = label
        name = np.full(n, -1)
        if before is not None and n and len(number):
            both = (before >= 0) & (group >= 0)
            old, new = p["sums"][0, k - 1], p["sums"][0, k]
            cell, m = before[both] * n + group[both], len(number)
            kept = np.bincount(cell, old[both], m * n).reshape(m, n) > 0.5 * held_by(before, old, m)[:, None]
            came = np.bincount(cell, new[both], m * n).reshape(m, n) > 0.5 * held_by(group, new, n)
            a, b = np.nonzero(kept & came)
            name[b] = number[a]
        fresh = name < 0
        name[fresh] = total + np.arange(fresh.sum())
        total += fresh.sum()
        before, number = group, name
        if not n:
            continue
        e, c, d, y = (np.bincount(label, p["sums"][q, k, nodes], n) for q in range(4))
        x, _, top = p["tops"][:, k, nodes]
        here = np.flatnonzero(np.isfinite(x))
        here = here[np.lexsort((x[here], label[here]))]
        highest, widest = np.zeros(n), np.zeros(n)
        np.maximum.at(highest, label[here], top[here])
        g, x = label[here], x[here]
        start = np.r_[True, g[1:] != g[:-1]]
        lowest = x[start][np.cumsum(start) - 1]
        step = np.where(np.r_[start[1:], True], lowest + 360, np.r_[x[1:], 0]) - x
        np.maximum.at(widest, g, step)
        ok = e > 0
        rows = np.c_[name, np.full(n, k), np.rad2deg(np.arctan2(d, c)) % 360, y / np.where(ok, e, 1), highest,
                     np.bincount(label, minlength=n), 360 - widest]
        out.append(rows[ok])
    t = pd.DataFrame(np.concatenate(out) if out else np.empty((0, 7)),
                     columns=["track_id", "hour", "lon", "lat", "amplitude", "members", "span"])
    return t.astype({"track_id": int, "hour": int})


def scene(label, rms):
    from waper.synthetic.backgrounds import red_noise
    from waper.synthetic.scenarios import ZOO_NOISE_MEMORY_HOURS, ZOO_NOISE_SPECTRUM, build

    made = build(*label.split("/"), res=1.0, dt_hours=1.0)
    da = made.v.sortby("latitude", ascending=False)
    da = da.sel(latitude=(da.latitude > 5) & (da.latitude < 89.9))
    v, lat, lon = da.values.astype(float), da.latitude.values, da.longitude.values
    if rms:
        v += red_noise(np.arange(len(v), dtype=float), lat, lon, rms=rms, seed=0, spectrum=ZOO_NOISE_SPECTRUM,
                       memory_hours=ZOO_NOISE_MEMORY_HOURS)
    return v, lat, lon, pd.DatetimeIndex(da.time.values), made.truth


def case(task):
    """Scores of one scene at every threshold."""
    warnings.filterwarnings("ignore")
    from benchmarks.bars import check
    from waper.evaluation.metrics import score
    from waper.evaluation.trackset import TrackSet
    from waper.synthetic.truth import Truth

    label, rms, part = task
    v, lat, lon, times, truth = scene(label, rms)
    p = prepare(v, lat, lon)
    inside = times[HALF : len(times) - HALF]
    truth = Truth(*(f[f.time.isin(inside)] for f in (truth.packets, truth.lineages, truth.events)))
    rows = []
    variants = [("main", 0, HALF, THRESHOLDS)] if part == "main" else [
        ("at the hour", 0, 0, THRESHOLDS), ("not per km", 1, HALF, CHANGES)]
    for which, link, half, levels in variants:
        strength = averaged(p["hourly"][link], half)
        for level in levels:
            w = wavetrains(p, strength, level)
            m = score(truth, TrackSet(w.assign(time=inside[w.hour - HALF]) if len(w) else
                                      TrackSet.empty().steps))
            verdict = check(label, m)
            rows.append({"variant": which, "rms": rms, "scene": label, "level": level, "passed": verdict["passed"],
                         "failed": "; ".join(k for k, ok in verdict["parts"].items() if not ok),
                         **{k: m[k] for k in ("n_truth", "n_missed", "n_tracks", "fragmentation", "weld_rate",
                                              "id_switches", "c_g_rel_error", "centre_rmse_deg", "recall")},
                         "wide": (w.span > 180).mean() if len(w) else 0.0,
                         "members": w.members.median() if len(w) else 0})
    return rows


def test(part: str, rms: float, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, rms, part) for s in SCENES]
    with ProcessPoolExecutor(3) as pool:
        t = pd.DataFrame([r for rows in pool.map(case, tasks) for r in rows])
    t.to_csv(out / f"scores_{part}_{rms:g}.csv", index=False)
    for (which, rms), g in t.groupby(["variant", "rms"], sort=False):
        table = g.pivot(index="scene", columns="level", values="passed").astype(bool).loc[SCENES]
        print(f"\n{which}, noise {rms} m/s: scenes passed of {len(table)}")
        print(table.sum().to_string())
        for name, r in table.iterrows():
            good = list(r.index[r])
            print(f"  {name:26s} passes at {', '.join(f'{x:g}' for x in good) or 'none'}")
        print(f"  one wavetrain over 180 deg, largest share of hours by level: {g.groupby('level').wide.max().round(2).to_dict()}")


def verify():
    """A standing wave packet at 50N: every link must be the gradient worked out by hand."""
    lat, lon = np.arange(89.0, 5, -1), np.arange(360.0)
    envelope = 30 * np.exp(-(((lon - 180) / 40) ** 2))
    wave = np.exp(-(((lat - 50) / 10) ** 2))[:, None] * envelope * np.cos(np.deg2rad(6 * (lon - 180)))
    p = prepare(np.repeat(wave[None], 60, 0), lat, lon)
    s = averaged(p["hourly"][0], HALF)[:, 30]
    row = np.abs(wave[39])
    peaks = [x for x in range(100, 261) if row[x] > row[x - 1] and row[x] >= row[x + 1]]
    hand = sorted((row[a] + row[b]) / great_circle_km(a, 50, b, 50) for a, b in pairwise(peaks))
    print("by hand ", np.round(hand[::-1][:6], 5))
    print("measured", np.round(np.sort(s)[::-1][:6], 5))
    w = wavetrains(p, averaged(p["hourly"][0], HALF), hand[-1] * 0.5)
    print(w.groupby("track_id")[["lon", "lat", "members", "span"]].agg(["min", "max"]).round(1).to_string(), len(w))
    half = averaged(np.ones((1, 60)), HALF)[0]
    print("window sums at hours 0, 24, 35, 59:", np.round(half[[0, 24, 35, 59]], 3), "expected 0.51, 1, 1, 0.51")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify()
    else:
        test(sys.argv[2], float(sys.argv[3]), Path(sys.argv[4]))
