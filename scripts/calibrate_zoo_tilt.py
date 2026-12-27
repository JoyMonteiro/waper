"""How much should the zoo's packets lean? No tracker is run.

    PYTHONPATH=. python scripts/calibrate_zoo_tilt.py

Direction of the wave at the scale of a packet. With a and b the northward and eastward parts of the
gradient term of the monogenic signal (n 4-24), the means of b^2 - a^2 and 2ab over a Gaussian of
800 km give twice the angle of the wavevector: degrees from east, positive poleward (crests
NW-SE). For a stationary Rossby wave energy travels along the wavevector. The squares give weight to
the places where v = 0, where the direction is well defined, and none to the crests, where it is not.
Counted at 25-70N where the amplitude, smoothed alike, is at least 20 m/s, weight cos(latitude).

ERA5 at 300 hPa, NH, April-December 2024 (development data), every 24 h. The zoo (seeds 0-99) is measured
in the same way for several standard deviations of the tilt it is given; the one to use is that at
which the 16-84% range of the measured angle is that of ERA5. Zero tilt is the null: the spread
that noise and finite packets make on their own.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from waper.io.fields import load_v
from waper.synthetic.scenarios import random_scene
from waper.tracking.packets.amplitude import Monogenic, _gaussian

ERA5 = Path(__file__).resolve().parents[1] / "datasets/era5_300hPa/1deg_hourly"
EDGES = np.arange(-90, 91, 2.0)
BANDS = ((25, 40), (40, 55), (55, 70))
TILTS = (0.0, 10.0, 20.0, 30.0, 40.0)


def histogram(v) -> np.ndarray:
    lat, lon = v.latitude.values, v.longitude.values
    parts = [np.stack([g.from_grid @ x for x in (f**2 + a**2 + b**2, b**2 - a**2, -2 * a * b)])
             for g, f, a, b in Monogenic()._parts(v)]  # a is towards the south
    energy, c, s = (_gaussian(x, lat, lon, 800.0) for x in np.stack(parts, axis=1))
    angle, strong = np.rad2deg(0.5 * np.arctan2(s, c)), energy >= 20.0**2
    weight = np.broadcast_to(np.cos(np.deg2rad(lat))[None, :, None], angle.shape)
    out = np.zeros((len(BANDS), EDGES.size - 1))
    for i, (low, high) in enumerate(BANDS):
        use = strong & ((lat >= low) & (lat < high))[None, :, None]
        out[i] = np.histogram(angle[use], EDGES, weights=weight[use])[0]
    return out


def month(m: int) -> np.ndarray:
    v = load_v(ERA5 / f"v300_2024{m:02d}.nc", coarsen=None)
    return histogram(v.isel(time=slice(0, None, 24)))


def zoo(task) -> np.ndarray:
    seed, sd = task
    return histogram(random_scene(seed, tilt_sd=sd).v.isel(time=slice(0, None, 4)))


def describe(name: str, h: np.ndarray) -> float:
    mid, p = 0.5 * (EDGES[1:] + EDGES[:-1]), h / h.sum()
    low, middle, high = np.interp([0.16, 0.5, 0.84], np.cumsum(p), EDGES[1:])
    share = "  ".join(f"|a|>{a}: {p[np.abs(mid) > a].sum():.2f}" for a in (20, 30, 45, 60))
    print(f"{name:20s} 16/50/84%: {low:5.1f} {middle:5.1f} {high:5.1f}  half-range "
          f"{(high - low) / 2:4.1f}  poleward {p[mid > 0].sum():.2f}  {share}")
    return (high - low) / 2


def main() -> None:
    tasks = [(seed, sd) for sd in TILTS for seed in range(100)]
    with ProcessPoolExecutor(6) as workers:
        first = workers.map(month, range(4, 13))
        scenes = list(workers.map(zoo, tasks, chunksize=10))
        months = list(first)
    total = np.sum(months, axis=0)
    target = describe("ERA5", total.sum(0))
    for (low, high), h in zip(BANDS, total, strict=True):
        describe(f"  ERA5 {low}-{high}N", h)
    each = [describe(f"  ERA5 month {m}", h.sum(0)) for m, h in enumerate(months, 4)]
    ranges = [describe(f"zoo, sd {sd:.0f}", np.sum([h for (_, x), h in zip(
        tasks, scenes, strict=True) if x == sd], axis=(0, 1))) for sd in TILTS]
    print(f"\ntilt sd that matches the ERA5 half-range of {target:.1f}: "
          f"{np.interp(target, ranges, TILTS):.0f}; months {min(each):.1f}-{max(each):.1f}: "
          f"{np.interp(min(each), ranges, TILTS):.0f}-{np.interp(max(each), ranges, TILTS):.0f}")


if __name__ == "__main__":
    main()
