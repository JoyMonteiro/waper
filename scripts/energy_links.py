"""Does a packet's energy come from another packet? One rule, tested on tagged linear waves and on ERA5.

    PYTHONPATH=.:scripts python scripts/energy_links.py linear|era5|score OUTDIR

Rule, chance levels and pass marks: ``datasets/experiments/2026-12-26-energy-handover.md``, written before the
first run. ``linear`` and ``era5`` write one pickle per scene or month; ``score`` reads them.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from probe_cosine_weight import config
from scipy.ndimage import gaussian_filter

from waper.io.fields import load_v
from waper.synthetic.scene import Grid, compose
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
KM = 111.195
LAT, LON = np.arange(73.75, 20, -2.5), np.arange(0, 360, 2.5)
COS = np.cos(np.deg2rad(LAT))
STEP, BACK = 6, 4  # hours between fields; steps traced back
EAST, NORTHWARD = np.arange(-20, 41, 4.0), np.arange(-12, 13, 4.0)
CONSTANT = 12.0
RULES = ("vectors", "constant", "still", "split")

# ERA5 v, 35-60N, April-November 2024, monthly mean removed: zonal wavenumbers 1-15
SHARE = np.array([.006, .020, .056, .083, .130, .147, .143, .115, .087, .064, .046, .034, .027, .023, .020])
TURN = np.array([-.0020, -.0013, .0043, .0103, .0219, .0324, .0436, .0514, .0590, .0711, .0787, .0867, .0883,
                 .0983, .1039])  # radians per hour
MEMORY = np.array([49., 65, 86, 63, 58, 63, 47, 35, 23, 18, 22, 18, 15, 22, 16])  # hours
VARIANCE = 163.0


def neighbours(east: float, north: float, hours: float):
    """Flat indices and weights that sample a field ``hours`` further along a constant motion."""
    y = (LAT[0] - (LAT + north * 3.6 * hours / KM)) / 2.5
    x = LON[None] / 2.5 + (east * 3.6 * hours / (KM * COS * 2.5))[:, None]
    y = np.clip(np.broadcast_to(y[:, None], x.shape), 0, LAT.size - 1)
    i, j = np.minimum(y.astype(int), LAT.size - 2), np.floor(x).astype(int)
    a, b = y - i, x - j
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (0, 1, (1 - a) * b), (1, 0, a * (1 - b)), (1, 1, a * b)):
        yield ((i + di) * LON.size + (j + dj) % LON.size), w


def sample(field: np.ndarray, *motion: float) -> np.ndarray:
    flat = field.reshape(len(field), -1)
    return sum(flat[:, at] * w.astype(np.float32) for at, w in neighbours(*motion))


def vectors(energy: np.ndarray) -> np.ndarray:
    """Best-matching (east, north) speed at each (time, latitude, longitude); the ends of the record stay NaN."""
    def local(x):
        return gaussian_filter(x, (0, 4, 6), mode=("nearest", "nearest", "wrap"), truncate=2.5)

    scaled = (energy / energy.max()).astype(np.float32)
    first, last = scaled[:-4], scaled[4:]
    best = np.full(first.shape, -np.inf, dtype=np.float32)
    out = np.full((*energy.shape, 2), np.nan)
    inner = out[2:-2]
    for u in EAST:
        for w in NORTHWARD:
            a, b = sample(first, u, w, -12), sample(last, u, w, 12)
            ma, mb = local(a), local(b)
            match = (local(a * b) - ma * mb) / np.sqrt(np.maximum((local(a * a) - ma**2) * (local(b * b) - mb**2), 1e-12))
            better = match > best
            best[better] = match[better]
            inner[better] = u, w
    return out


def trace(weight: np.ndarray, t: int, motion) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the energy of ``weight`` (latitude, longitude) at step ``t`` was 24 h before: rows, columns, energy."""
    i, j = np.nonzero(weight)
    lat, lon = LAT[i].copy(), LON[j].copy()
    for s in range(BACK):
        row = np.clip(np.rint((LAT[0] - lat) / 2.5).astype(int), 0, LAT.size - 1)
        col = np.rint(lon / 2.5).astype(int) % LON.size
        u, w = motion(t - s, row, col)
        lon = (lon - u * 3.6 * STEP / (KM * np.cos(np.deg2rad(lat)))) % 360
        lat = np.clip(lat - w * 3.6 * STEP / KM, LAT[-1], LAT[0])
    row = np.clip(np.rint((LAT[0] - lat) / 2.5).astype(int), 0, LAT.size - 1)
    return row, np.rint(lon / 2.5).astype(int) % LON.size, weight[i, j]


def largest(labels: np.ndarray, energy: np.ndarray) -> tuple[int, float]:
    """Track with the largest share of the energy, and that share."""
    held = np.bincount(labels, weights=energy)
    if held[1:].sum() == 0:
        return 0, 0.0
    who = int(held[1:].argmax()) + 1
    return who, float(held[who] / energy.sum())


def follow(v: xr.DataArray, seed: int, sources=None) -> dict:
    """Track one record, trace every birth, and keep what the scores need."""
    result = track_packets(v, config("total"))
    grid = {"latitude": LAT, "longitude": LON}
    wrapped = xr.concat([result.amplitude, result.amplitude.isel(longitude=[0]).assign_coords(longitude=[360.0])],
                        "longitude") if result.amplitude.longitude.values[0] == 0 else result.amplitude
    energy = wrapped.interp(grid, kwargs={"fill_value": "extrapolate"}).values.astype(float) ** 2
    basins = result.basins.sel(grid, method="nearest").values
    field = vectors(energy)
    motions = {"vectors": lambda t, r, c: field[t, r, c].T, "still": lambda t, r, c: (0.0, 0.0),
               "constant": lambda t, r, c: (CONSTANT, 0.0)}
    steps, n, rng = result.steps, len(energy), np.random.default_rng(seed)
    index = {t: i for i, t in enumerate(pd.DatetimeIndex(v.time.values))}
    seen = steps[~steps.coasted].assign(k=lambda x: x.time.map(index))
    life = seen.groupby("track_id").k.agg(["min", "max"])
    split = result.events[result.events.kind == "split"].set_index("track_id").other_track_id
    rows = []
    for child, (start, end) in life.iterrows():
        if start < BACK + 2 or start > n - 1 - 8 or (end - start) * STEP < 24:
            continue
        mask = basins[start] == child
        if not mask.any():
            continue
        weight = energy[start] * COS[:, None] * mask
        before = basins[start - BACK]
        here = seen[(seen.track_id == child) & (seen.k == start)].iloc[0]
        row = {"child": child, "k": start, "end": end, "lon": here.lon, "lat": here.lat, "alive": np.unique(before[before > 0])}
        for name, motion in motions.items():
            r, c, e = trace(weight, start, motion)
            row[name], row[f"{name} share"] = largest(before[r, c], e)
            days = rng.choice([d for d in (*range(-25, -4), *range(5, 26)) if 0 <= start - BACK + 4 * d < n], 20)
            row[f"{name} chance"] = np.mean([largest(basins[start - BACK + 4 * d][r, c], e)[1] >= 0.5 for d in days])
        row["split"], row["split share"] = int(split.get(child, 0)), 1.0
        if sources is not None:
            now, then = sources(start), sources(start - BACK)
            part = (now * mask).sum((1, 2))
            whole = then.sum((1, 2))
            share = np.zeros(int(basins.max()) + 1)
            for j in np.flatnonzero(whole > 0):
                share += part[j] / part.sum() * np.bincount(before.ravel(), (then[j]).ravel(), share.size) / whole[j]
            share[0] = 0
            row["true"], row["true share"] = int(share.argmax()), float(share.max())
        rows.append(row)
    return {"births": pd.DataFrame(rows), "life": life, "events": result.events, "steps": seen, "n": n,
            "energy": energy.astype(np.float32), "basins": basins.astype(np.int16), "vectors": field.astype(np.float32),
            "times": v.time.values}


def linear(job) -> None:
    seed, target = job
    if target.exists():
        return
    rng, days, spin = np.random.default_rng(seed), 30, 15
    grid = Grid(float(days), 2.5, float(STEP))
    count = rng.poisson(3 * (days + spin))
    t0, x0 = rng.uniform(-24 * spin, 24 * days, count), rng.uniform(0, 360, count)
    y0, phase = rng.uniform(30, 65, count), rng.uniform(0, 2 * np.pi, count)
    size, k = np.sqrt(SHARE / MEMORY), np.arange(1, 16)

    def waves(hour: float, lat: np.ndarray) -> np.ndarray:
        """Complex wave of each source (source, latitude, longitude) at one time."""
        age = np.maximum(hour - t0, 0)
        c = size * np.exp(-1j * np.outer(age, TURN) - age[:, None] / MEMORY - 1j * np.outer(np.deg2rad(x0), k))
        c *= ((1 - np.exp(-age / 12)) * np.exp(1j * phase))[:, None]
        along = c @ np.exp(1j * np.outer(k, np.deg2rad(grid.lon)))
        return np.exp(-0.5 * ((lat[None] - y0[:, None]) / 10) ** 2)[:, :, None] * along[:, None]

    v = np.stack([waves(h, grid.abs_lat).sum(0).real for h in grid.hours])
    band = (grid.abs_lat >= 35) & (grid.abs_lat <= 60)
    v *= np.sqrt(VARIANCE / v[:, band].var())
    scene = compose("linear", [], grid, background=v)
    out = follow(scene.v, seed, lambda t: np.abs(waves(t * STEP, LAT)) ** 2 * COS[:, None])
    pd.to_pickle(out, target)


def era5(job) -> None:
    month, target = job
    if target.exists():
        return
    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_2024{month:02d}.nc", start=f"2024-{month:02d}-01T00",
               coarsen=None).isel(time=slice(None, None, STEP)).load()
    pd.to_pickle(follow(v, month), target)


def patch(parts: list[dict], draws: int = 200) -> tuple[float, float, np.ndarray]:
    """Largest mean energy 72 h later and 3500-8000 km east of a peak, over that at the peak; place; chance."""
    rng, east = np.random.default_rng(0), np.arange(3500, 8001, 250.0)
    top, sums, chance = 0.0, np.zeros(east.size), np.zeros((draws, east.size))
    count = 0
    for p in parts:
        e = p["energy"].astype(float)
        e = e - e.mean(0)
        near = np.abs(LAT[:, None] - LAT[None]) <= 10
        smooth = np.einsum("ab,tbx->tax", near * COS / (near * COS).sum(1, keepdims=True), e)
        s = p["steps"]
        s = s[s.lat.between(35, 60) & (s.k + 12 < p["n"])]
        row = np.abs(LAT[:, None] - s.lat.to_numpy(float)).argmin(0)
        x = (s.lon.to_numpy(float)[:, None] + east / (KM * COS[row])[:, None]) / 2.5
        a = np.floor(x).astype(int)
        b, k = x - a, s.k.to_numpy(int)

        def mean(day, row=row, a=a, b=b, k=k, smooth=smooth, n=p["n"]):
            f = smooth[(k + 12 + 4 * day) % n, row]
            left = np.take_along_axis(f, a % LON.size, 1)
            return (left * (1 - b) + np.take_along_axis(f, (a + 1) % LON.size, 1) * b).sum(0)

        whole = p["n"] // 4
        sums += mean(0)
        for i in range(draws):
            chance[i] += mean(int(rng.integers(5, whole - 4)))
        at = np.rint(s.lon.to_numpy(float) / 2.5).astype(int) % LON.size
        top += smooth[k, row, at].sum()
        count += len(s)
    return sums.max() / top, float(east[sums.argmax()]), chance.max(1) / top


def ends(p: dict, name: str) -> pd.DataFrame:
    """For each birth with a parent: does it end within 48 h, and what share of the other tracks alive does?"""
    rows, last = [], p["life"]["max"]
    for b in p["births"].itertuples(index=False):
        b = dict(zip(p["births"].columns, b, strict=True))
        parent = b[name] if b[f"{name} share"] >= 0.5 else 0
        others = [o for o in b["alive"] if o not in (parent, b["child"]) and o in last.index]
        if parent and others and parent in last.index:
            rows.append((last[parent] <= b["k"] + 8, np.mean([last[o] <= b["k"] + 8 for o in others])))
    return pd.DataFrame(rows, columns=["parent", "others"]).astype(float)


def score(out: Path) -> None:
    rng = np.random.default_rng(0)
    sets = {n: [pd.read_pickle(f) for f in sorted(out.glob(f"{n}_*.pkl"))] for n in ("linear", "era5")}
    for name, parts in sets.items():
        if not parts:
            continue
        births = [p["births"] for p in parts]
        days = sum(p["n"] for p in parts) * STEP / 24
        life = np.concatenate([(p["life"]["max"] - p["life"]["min"]) * STEP for p in parts])
        rows = pd.concat(births)
        print(f"\n{name.upper()}: {len(parts)} records, {len(rows)} births ({len(rows) / days:.1f} a day), median life of a track "
              f"{np.median(life):.0f} h")
        speed = np.concatenate([p["vectors"][2:-2][p["basins"][2:-2] > 0] for p in parts])
        print(f"  motion vectors inside basins: east {np.median(speed[:, 0]):.0f} m/s ({np.percentile(speed[:, 0], 25):.0f} to "
              f"{np.percentile(speed[:, 0], 75):.0f}), north {np.median(speed[:, 1]):.0f} ({np.percentile(speed[:, 1], 25):.0f} to "
              f"{np.percentile(speed[:, 1], 75):.0f})")
        for rule in RULES:
            joined = rows[f"{rule} share"].ge(0.5) & rows[rule].gt(0)
            text = f"  {rule:9s} births with a parent {joined.mean():.0%}"
            if rule != "split":
                x = np.array([(b[f"{rule} share"].ge(0.5).sum(), b[f"{rule} chance"].sum(), len(b)) for b in births])
                boot = np.array([np.random.default_rng(i).binomial(1, rows[f"{rule} chance"]).mean() for i in range(2000)])
                text += f", chance {x[:, 1].sum() / x[:, 2].sum():.0%} (97.5th percentile {np.percentile(boot, 97.5):.0%})"
            if "true" in rows:
                truth = rows["true"].where(rows["true share"] >= 0.5, 0)
                right, wrong = (joined & (rows[rule] == truth)).sum(), (joined & (rows[rule] != truth)).sum()
                net = []
                for _ in range(2000):
                    b = pd.concat([births[i] for i in rng.integers(0, len(births), len(births))])
                    j = b[f"{rule} share"].ge(0.5) & b[rule].gt(0)
                    ok = b[rule] == b["true"].where(b["true share"] >= 0.5, 0)
                    net.append((j & ok).sum() - (j & ~ok).sum())
                text += (f"; right {right} of {(truth > 0).sum()} true, wrong {wrong}: {right / max(right + wrong, 1):.0%} of joins right, "
                         f"right - wrong {right - wrong} ({np.percentile(net, 2.5):.0f} to {np.percentile(net, 97.5):.0f})")
            e = [ends(p, rule) for p in parts]
            gap = [pd.concat([e[i] for i in rng.integers(0, len(e), len(e))]).mean() for _ in range(2000)]
            gap = np.array([g["parent"] - g["others"] for g in gap])
            m = pd.concat(e).mean()
            text += (f"; ends within 48 h: parents {m['parent']:.0%}, others {m['others']:.0%}, difference {m['parent'] - m['others']:+.0%} "
                     f"({np.percentile(gap, 2.5):+.0%} to {np.percentile(gap, 97.5):+.0%})")
            print(text)
        size, place, chance = patch(parts)
        print(f"  energy 72 h later downstream: {size:.3f} of that at the peak, {place:.0f} km east; chance median {np.median(chance):.3f}, "
              f"97.5th percentile {np.percentile(chance, 97.5):.3f}, share of draws as large {np.mean(chance >= size):.3f}")


def main(what: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if what == "score":
        score(out)
        return
    if what == "linear":
        jobs, work = [(s, out / f"linear_{s:02d}.pkl") for s in range(16)], linear
    else:
        jobs, work = [(m, out / f"era5_{m:02d}.pkl") for m in range(4, 12)], era5
    with ProcessPoolExecutor(4) as workers:
        list(workers.map(work, jobs))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
