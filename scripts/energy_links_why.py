"""Post hoc: why the energy rule fails, and what the downstream patch looks like. Reads ``energy_links.py`` output.

    PYTHONPATH=.:scripts python scripts/energy_links_why.py truth|joins|patch OUTDIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from energy_links import COS, KM, LAT, LON

EAST = np.arange(3000, 9001, 250.0)


def parts(out: Path, name: str) -> list[dict]:
    return [pd.read_pickle(f) for f in sorted(out.glob(f"{name}_*.pkl"))]


def truth(out: Path) -> None:
    """Joins that are right if the bar for a true parent is lowered; the largest true share is always the candidate."""
    b = pd.concat([p["births"] for p in parts(out, "linear")])
    print("largest true share: quartiles and 90th percentile", np.percentile(b["true share"], [25, 50, 75, 90]).round(2))
    for bar in (0.5, 0.35, 0.25, 0.15, 0.0):
        real = b["true"].where(b["true share"] >= bar, 0)
        line = [f"bar {bar:.2f}: {(real > 0).mean():4.0%} of births have a true parent; share of joins right:"]
        for rule in ("vectors", "constant", "still", "split"):
            j = b[f"{rule} share"].ge(0.5) & b[rule].gt(0)
            line.append(f"{rule} {(b[rule] == real)[j].mean():.0%}")
        print(" ".join(line))


def joins(out: Path) -> None:
    """How far the parent's peak is from the new one, and how strong parents are."""
    for name in ("linear", "era5"):
        rows = []
        for p in parts(out, name):
            s = p["steps"].set_index(["track_id", "k"])
            last = p["life"]["max"]
            for b in p["births"].to_dict("records"):
                parent = b["vectors"] if b["vectors share"] >= 0.5 else 0
                alive = [t for t in b["alive"] if (t, b["k"] - 4) in s.index]
                if parent not in alive or len(alive) < 2:
                    continue
                a = s.loc[(parent, b["k"] - 4)]
                rank = {t: float(s.loc[(t, b["k"] - 4)].amplitude) for t in alive}
                east = ((b["lon"] - a.lon + 180) % 360 - 180) * KM * np.cos(np.deg2rad((a.lat + b["lat"]) / 2))
                near = [t for t in alive if t != parent and abs(rank[t] - rank[parent]) <= 3]
                rows.append((east, abs(b["lat"] - a.lat) * KM, rank[parent], np.mean([rank[t] for t in alive if t != parent]),
                             last[parent] <= b["k"] + 8, np.mean([last[t] <= b["k"] + 8 for t in near]) if near else np.nan))
        r = pd.DataFrame(rows, columns=["east", "north", "parent", "others", "ends", "similar"]).astype(float)
        m = r.dropna()
        print(f"{name}: {len(r)} joins; new peak lies {r.east.median():.0f} km east of the parent 24 h before (quartiles "
              f"{r.east.quantile(.25):.0f} to {r.east.quantile(.75):.0f}), {r.north.median():.0f} km north or south; amplitude of parents "
              f"{r.parent.mean():.1f}, of others {r.others.mean():.1f} m/s; ends within 48 h: parents {m.ends.mean():.0%}, others "
              f"within 3 m/s of the parent {m.similar.mean():.0%} (n {len(m)})")


def profile(p: dict, s: pd.DataFrame, smooth: np.ndarray, lag: int, day: int) -> np.ndarray:
    row = np.abs(LAT[:, None] - s.lat.to_numpy(float)).argmin(0)
    x = (s.lon.to_numpy(float)[:, None] + EAST / (KM * COS[row])[:, None]) / 2.5
    a = np.floor(x).astype(int)
    f = smooth[(s.k.to_numpy(int) + lag // 6 + 4 * day) % p["n"], row]
    w = x - a
    return (np.take_along_axis(f, a % LON.size, 1) * (1 - w) + np.take_along_axis(f, (a + 1) % LON.size, 1) * w).sum(0)


def patch(out: Path, draws: int = 200) -> None:
    """Downstream energy by hours after the peak, and for peaks whose track ends within 48 h or lives on."""
    for name in ("era5", "linear"):
        data, rng = parts(out, name), np.random.default_rng(1)
        ready = []
        for p in data:
            e = p["energy"].astype(float)
            e -= e.mean(0)
            near = np.abs(LAT[:, None] - LAT[None]) <= 10
            smooth = np.einsum("ab,tbx->tax", near * COS / (near * COS).sum(1, keepdims=True), e)
            s = p["steps"][p["steps"].lat.between(35, 60)].copy()
            s["left"] = (s.track_id.map(p["life"]["max"]) - s.k) * 6
            ready.append((p, s, smooth))
        shifts = [[int(rng.integers(5, p["n"] // 4 - 4)) for p in data] for _ in range(draws)]
        print(name)
        for label, pick in (("all peaks", lambda s: s.left >= 0), ("track ends within 48 h", lambda s: s.left <= 48),
                            ("track lives on for more than 72 h", lambda s: s.left > 72)):
            for lag in ((48, 72, 96, 120) if label == "all peaks" else (72,)):
                use = [(p, s[pick(s) & (s.k + lag // 6 < p["n"]) & (s.k + 8 < p["n"])], f) for p, s, f in ready]
                top = sum(f[s.k.to_numpy(int), np.abs(LAT[:, None] - s.lat.to_numpy(float)).argmin(0),
                            np.rint(s.lon.to_numpy(float) / 2.5).astype(int) % LON.size].sum() for _, s, f in use)
                got = sum(profile(p, s, f, lag, 0) for p, s, f in use) / top
                chance = np.array([sum(profile(p, s, f, lag, d) for (p, s, f), d in zip(use, day, strict=True)).max()
                                   for day in shifts]) / top
                print(f"  {label}, {lag} h later: {got.max():.3f} at {EAST[got.argmax()]:.0f} km ({EAST[got.argmax()] / (3.6 * lag):.0f} m/s "
                      f"from the peak); chance 97.5th percentile {np.percentile(chance, 97.5):.3f}, as large in {np.mean(chance >= got.max()):.1%}"
                      f" (n {sum(len(s) for _, s, _ in use)})")


if __name__ == "__main__":
    {"truth": truth, "joins": joins, "patch": patch}[sys.argv[1]](Path(sys.argv[2]))
