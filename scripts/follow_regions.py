"""Follow whole ridges and troughs of v, however weak, hour by hour and across gaps of up to 12 h.

    PYTHONPATH=.:scripts python scripts/follow_regions.py check | synthetic {vectors,no} 6 3 12 | era5

Test 1 of superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md. Rules and marks:
datasets/experiments/2026-12-26-follow-regions.md.

Region: each maximum of v (ridge) or -v (trough) owns the cells from which steepest ascent leads to it.
Join  : the regions of one hour are moved to the next with the motion vectors; two regions are joined if
        each is the one the other overlaps most (area, same sign).
Gap   : the last region of an ended track is carried on by the vectors for up to 12 h, and joined by the
        same rule to a region that no running track took.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import numpy as np
import pandas as pd
from follow_extrema import DY, blur, load

CARRY, WINDOW_KM = 12, 300
SHIFTS = (2, 3, 4, 5)  # days; vectors of another day of the same week


def regions(v, lat, cos):
    """Label of every cell (-1: none), and one row per region: sign, latitude, column, strength."""
    ny, nx = v.shape
    z = np.abs(v)
    best, to = np.zeros_like(z), np.arange(ny * nx).reshape(ny, nx)
    index = to.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == dj == 0:
                continue
            rows = np.arange(ny) + di
            ok = (rows >= 0) & (rows < ny)
            near = np.roll(v[np.clip(rows, 0, ny - 1)], -dj, 1)
            there = np.roll(index[np.clip(rows, 0, ny - 1)], -dj, 1)
            step = np.hypot(di, dj * cos)[:, None] * DY
            climb = np.where(ok[:, None], (near * np.sign(v) - z) / step, -1)
            up = climb > best
            best[up], to[up] = climb[up], there[up]
            tied = ok[:, None] & (near == v) & (best == 0) & (there < to)  # one ridge, two equal cells
            to[tied] = there[tied]
    to = to.ravel()
    while True:
        further = to[to]
        if (further == to).all():
            break
        to = further
    tops, label = np.unique(to, return_inverse=True)
    i, j = np.unravel_index(tops, v.shape)
    keep = (lat[i] >= 20) & (lat[i] <= 80) & (v[i, j] != 0)
    number = np.where(keep, np.cumsum(keep) - 1, -1)
    table = np.c_[np.sign(v[i, j]), lat[i], j, z[i, j]][keep]
    return number[label].reshape(v.shape), table


def mutual(overlap):
    """Pairs (a, b), each the other's largest overlap."""
    if 0 in overlap.shape:
        return []
    b, a = overlap.argmax(1), overlap.argmax(0)
    return [(m, n) for m, n in enumerate(b) if a[n] == m and overlap[m, n] > 0]


def shared(before, after, sign_a, sign_b, area):
    """Area that every region of one map shares with every region of the other, same sign only."""
    ok = (before >= 0) & (after >= 0)
    na, nb = len(sign_a), len(sign_b)
    out = np.bincount(before[ok] * nb + after[ok], weights=area[ok], minlength=na * nb).reshape(na, nb)
    return out * (sign_a[:, None] == sign_b[None])


def follow(v, lat, motion, carry=CARRY):
    """Label maps, region tables, and the track number of every region of every hour."""
    cos = np.clip(np.cos(np.deg2rad(lat)), 0.01, None)
    area = np.repeat(cos[:, None], v.shape[2], 1)
    maps, tables = zip(*(regions(x, lat, cos) for x in v), strict=True)
    row, col = np.mgrid[: v.shape[1], : v.shape[2]].astype(float)
    tracks, last, count = [np.arange(len(tables[0]))], {}, len(tables[0])
    last = {t: (0, t) for t in range(count)}  # track: hour and region where it was last seen
    for k in range(1, len(v)):
        now = np.full(len(tables[k]), -1)
        y, x, moved = row.copy(), col.copy(), {}
        for lag in range(1, min(carry, k) + 1):  # where was each cell lag hours ago?
            if motion is None:
                moved[lag] = maps[k - lag]
                continue
            u, w = motion[k - lag]
            i, j = np.clip(np.rint(y).astype(int), 0, len(lat) - 1), np.rint(x).astype(int) % v.shape[2]
            y, x = np.clip(y + w[i, j] / DY, 0, len(lat) - 1), x - u[i, j] / (DY * cos[i])
            i, j = np.clip(np.rint(y).astype(int), 0, len(lat) - 1), np.rint(x).astype(int) % v.shape[2]
            moved[lag] = maps[k - lag][i, j]
        sign = tables[k][:, 0]
        for a, b in mutual(shared(moved[1], maps[k], tables[k - 1][:, 0], sign, area)):
            now[b] = tracks[k - 1][a]
        running = set(now[now >= 0])
        ended = [(t, *seen) for t, seen in last.items() if t not in running and k - seen[0] <= carry]
        new = np.flatnonzero(now < 0)
        if ended and len(new):
            full = {lag: shared(m, maps[k], tables[k - lag][:, 0], sign, area) for lag, m in moved.items()}
            overlap = np.array([full[k - hour][a, new] for _, hour, a in ended])
            for m, n in mutual(overlap):
                now[new[n]] = ended[m][0]
        for b in np.flatnonzero(now < 0):
            now[b] = count
            count += 1
        for b, t in enumerate(now):
            last[t] = (k, b)
        tracks.append(now)
    return maps, tables, tracks


def flow(a, b, km, cos):
    """As ``follow_extrema.flow``, with the fields smoothed together, which is faster."""
    mean, change = np.moveaxis(blur(np.stack([(a + b) / 2, b - a], 1), 100, cos), 1, 0)
    gx = (np.roll(mean, -1, 1) - np.roll(mean, 1, 1)) / (2 * DY * cos[:, None])
    gy = -np.gradient(mean, axis=0) / DY
    products = np.stack([gx * gx, gx * gy, gy * gy, gx * change, gy * change], 1)
    xx, xy, yy, xt, yt = np.moveaxis(blur(products, km, cos), 1, 0)
    extra = 0.02 * (xx + yy)
    det = (xx + extra) * (yy + extra) - xy * xy
    return -((yy + extra) * xt - xy * yt) / det, -((xx + extra) * yt - xy * xt) / det


def vectors(v, lat):
    cos = np.clip(np.cos(np.deg2rad(lat)), 0.01, None)
    return [flow(a, b, WINDOW_KM, cos) for a, b in pairwise(v)]


# --- 1a: synthetic -----------------------------------------------------------------------------------

LEVEL = 10.0  # m/s; a true ridge or trough weaker than this is not scored
SCENES = [("S01", None, s) for s in range(6)] + [
    ("S07", f"depth_0.6_seed_{d}", s) for d in (13, 25, 31) for s in (0, 1)]


def scene(name, variant, seed, rms):
    from waper.synthetic.backgrounds import red_noise
    from waper.synthetic.scenarios import ZOO_NOISE_MEMORY_HOURS, ZOO_NOISE_SPECTRUM, build

    made = build(name, variant, res=1.0, dt_hours=1.0)
    da = made.v.sortby("latitude", ascending=False)
    da = da.sel(latitude=(da.latitude > 5) & (da.latitude < 89.9))
    v, lat = da.values.astype(float), da.latitude.values
    if rms:
        v += red_noise(np.arange(len(v), dtype=float), lat, da.longitude.values, rms=rms, seed=seed,
                       spectrum=ZOO_NOISE_SPECTRUM, memory_hours=ZOO_NOISE_MEMORY_HOURS)
    true = made.truth.lineages
    hour = ((true.time - true.time.min()) / pd.Timedelta("1h")).round().astype(int)
    return v, lat, da.longitude.values, true.assign(hour=hour)


def score(task):
    """Joins that stay on the same true ridge or trough, and true ridges that keep their track."""
    name, variant, seed, rms, how = task
    v, lat, lon, true = scene(name, variant, seed, rms)
    maps, tables, tracks = follow(v, lat, vectors(v, lat) if how == "vectors" else None)
    holds, owner = [{} for _ in v], {}  # region -> true ridge; (true ridge, hour) -> track
    for r in true[true.signed_amplitude.abs() >= LEVEL].itertuples():
        i = int(np.clip(np.rint(lat[0] - r.lat), 0, len(lat) - 1))
        a = maps[r.hour][i, int(np.rint(r.lon - lon[0])) % len(lon)]
        if a < 0 or tables[r.hour][a, 0] != np.sign(r.signed_amplitude):
            owner[r.lineage_id, r.hour] = -1  # the wind there has the other sign
            continue
        owner[r.lineage_id, r.hour] = tracks[r.hour][a]
        if abs(r.signed_amplitude) > holds[r.hour].get(a, (0, 0))[0]:
            holds[r.hour][a] = (abs(r.signed_amplitude), r.lineage_id)
    seen, joins = {}, []
    for k, now in enumerate(tracks):
        for b, t in enumerate(now):
            if t in seen:
                before, a = seen[t]
                if a in holds[before] and (holds[before][a][1], k) in owner:
                    joins.append((holds[k].get(b, (0, None))[1] == holds[before][a][1], k - before > 1))
            seen[t] = (k, b)
    joins = np.array(joins)
    keep = {lag: [owner[c, k] == t for (c, k0), t in owner.items() if t >= 0 for k in [k0 + lag] if (c, k) in owner]
            for lag in (1, 24)}
    return {"scene": name, "variant": variant or "", "seed": seed, "motion": how, "rms": rms,
            "joins": len(joins), "right": joins[:, 0].sum(),
            "gap_joins": joins[:, 1].sum(), "gap_right": (joins[:, 0] & joins[:, 1]).sum(),
            "steps": len(keep[1]), "kept": sum(keep[1]), "pairs24": len(keep[24]), "kept24": sum(keep[24])}


def synthetic(tasks):
    with ProcessPoolExecutor(3) as pool:
        t = pd.DataFrame(pool.map(score, tasks))
    print(t.to_string())
    g = t.groupby(["motion", "rms", "scene"])[list(t.columns[5:])].sum()
    for (how, rms, name), r in g.iterrows():
        gaps = f"{r.gap_right / r.gap_joins:.1%} of {r.gap_joins:.0f}" if r.gap_joins else "none"
        print(f"{name}, {how} motion, noise {rms} m/s: joins on the same true ridge {r.right / r.joins:.1%} of {r.joins:.0f} "
              f"(across gaps {gaps}); true ridges that keep their track for 1 h {r.kept / r.steps:.1%}, "
              f"24 h {r.kept24 / r.pairs24:.1%}")


# --- 1b: ERA5 ----------------------------------------------------------------------------------------


def lives(result):
    """Hours seen and top strength of every track."""
    _, tables, tracks = result
    t = pd.DataFrame({"track": np.concatenate(tracks), "top": np.concatenate([x[:, 3] for x in tables])})
    return t.groupby("track").top.agg(["size", "max"])


def describe(name, result):
    life = lives(result)
    strong = life[life["max"] >= 20]["size"]
    share = strong[strong >= 24].sum() / strong.sum()
    print(f"{name:28s} share of hours in tracks of 24 h or more {share:.1%}; median {strong.median():.0f} h; "
          f"{len(strong)} tracks reach 20 m/s, {len(life)} in all", flush=True)
    return share


def case(task):
    how, carry = task
    v, lat, _ = load()
    motion = vectors(v, lat)
    if how == "none":
        motion = None
    elif how:
        motion = [motion[(k + 24 * how) % len(motion)] for k in range(len(motion))]
    return follow(v, lat, motion, carry)


def era5():
    tasks = {"vectors, gaps up to 12 h": (0, 12), "no vectors, gaps up to 12 h": ("none", 12),
             **{f"vectors {s} days off": (s, 12) for s in SHIFTS}, "vectors, no gaps bridged": (0, 1)}
    with ProcessPoolExecutor(3) as pool:
        for name, result in zip(tasks, pool.map(case, tasks.values()), strict=True):
            describe(name, result)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        synthetic([("S01", None, 0, 0, "vectors"), ("S07", "depth_0.6_seed_13", 0, 0, "vectors")])
    elif what == "synthetic":  # vectors or no; the noise levels to run, 6 m/s being the main one
        synthetic([(*s, float(rms), sys.argv[2]) for rms in sys.argv[3:] for s in SCENES])
    else:
        era5()
