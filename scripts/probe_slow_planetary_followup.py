"""Two questions left by ``probe_slow_planetary.py``, asked after seeing its result.

    PYTHONPATH=.:scripts python scripts/probe_slow_planetary_followup.py

  1  The moving wavenumber-4 packet for other phase speeds. Its zonal wave k oscillates at a fixed
     longitude with frequency proportional to k c_g - 4 (c_g - c_p), which is zero at
     k = 4 (1 - c_p / c_g): that part of the packet is stationary, although the packet moves.
  2  The zoo (seeds 0-99) with the variance of zonal waves 1-3 of its noise multiplied by a factor,
     to bring their share of the variance of v at 20-80N near that of real data (17-21%).

The zoo's noise is rebuilt here as it was before its recalibration of 2026-12-24. Run this at the
commit that added it; later the rebuilt noise is not the one in the scenes.
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import probe_slow_planetary as slow

from waper.synthetic.backgrounds import red_noise


def packets() -> pd.DataFrame:
    half, c, out = 1 / np.sqrt(2 * np.log(2)), np.cos(np.deg2rad(51.25)), []
    for c_g, c_p in ((20, -6), (22, 0), (22, 8), (22, 15)):
        v = slow.packet(51.25, 35, 90 * c, 40 * c * half, 10 * half, 0, c_g, c_p)
        out.append({"c_g": c_g, "c_p": c_p, "stationary k": round(4 * (1 - c_p / c_g), 1), **{
            w: round(float(slow.SlowRemoved(w).compute(v).values[20:41].max((1, 2)).min()), 1)
            for w in slow.WINDOWS}})
    return pd.DataFrame(out)


def zoo(task):
    seed, factor, window = task
    scene = slow.random_scene(seed)
    v = scene.v
    hours = (v.time.values - v.time.values[0]) / np.timedelta64(1, "h")
    noise = red_noise(hours, np.abs(v.latitude.values), v.longitude.values,
                      rms=scene.meta["noise_rms"], seed=seed)
    long_waves = slow.slow_part(v.copy(data=noise), "all")
    v = v - ((1 - np.sqrt(factor)) * long_waves).astype(v.dtype)
    config = dataclasses.replace(slow.default_config(), amplitude_field=f"slow:{window}")
    rows = (v.latitude.values >= 20) & (v.latitude.values <= 80)
    area = np.cos(np.deg2rad(v.latitude.values[rows]))[None, :, None]
    eddy = v.values[:, rows] - v.values[:, rows].mean(-1, keepdims=True)
    share = ((slow.slow_part(v, "all")[:, rows] ** 2 * area).sum(), (eddy**2 * area).sum())
    return task, slow.score(scene.truth, slow.PacketTracker(config).run(v)), share


def main() -> None:
    print(packets().to_string(index=False))
    runs = [(factor, w) for factor in (1.0, 0.61, 0.48) for w in ("none", "10")]
    with ProcessPoolExecutor(8) as workers:
        done = list(workers.map(zoo, [(i, *r) for r in runs for i in range(100)], chunksize=4))
    rows = []
    for run in runs:
        mine = [d for d in done if d[0][1:] == run]
        z, share = slow.pool(d[1] for d in mine), np.sum([d[2] for d in mine], axis=0)
        rows.append({"factor": run[0], "window": run[1], "k1-3 share": share[0] / share[1],
                     "idf1": z["idf1"], "pod": z["track_pod"], "far": z["track_far"],
                     "false": z["_false_tracks"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
