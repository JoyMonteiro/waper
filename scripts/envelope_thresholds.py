"""Area covered, connected regions and peaks against the amplitude cut, for both envelopes, smoothed and not. April-November 2024 by default, 6-hourly.

    PYTHONPATH=.:scripts python scripts/envelope_thresholds.py OUTDIR [JOBS] [YYYYMM ...]

Describes the fields only; no track and no score. 20-75N, area weighted. Smoothed: T21 and 24 h mean.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import candidate_tracks as ct
import numpy as np
import pandas as pd
from scipy.ndimage import label

from waper.evaluation.legacy import default_config
from waper.tracking.packets.amplitude import make_field, smooth

CUTS = np.arange(10, 41, 2)
FIELDS = ("zimin_zonal", "monogenic")


def regions(inside: np.ndarray) -> tuple[int, np.ndarray]:
    """Number of connected regions, periodic in longitude, and their labels."""
    lab, n = label(inside, structure=np.ones((3, 3)))
    root = np.arange(n + 1)

    def find(a):
        while root[a] != a:
            a = root[a]
        return a
    for i in range(lab.shape[0]):
        for j in (i - 1, i, i + 1):
            if 0 <= j < lab.shape[0] and lab[i, -1] and lab[j, 0]:
                root[find(lab[i, -1])] = find(lab[j, 0])
    lab = np.array([find(a) for a in range(n + 1)])[lab]
    return len(np.unique(lab[lab > 0])), lab


def month(task) -> dict:
    name, m, smoothed = task
    c = default_config()
    v = ct.load(m)
    amp = make_field(name, total_wavenumbers=c.monogenic_wavenumbers, truncation=c.monogenic_truncation, zonal_wavenumbers=c.envelope_wavenumbers).compute(v)
    if smoothed:
        amp = smooth(amp, "t21", 24.0)
    amp = amp.where((amp.latitude >= 20) & (amp.latitude <= 75), drop=True)
    w = np.broadcast_to(np.cos(np.deg2rad(amp.latitude.values))[:, None], amp.shape[1:])
    lon, out = amp.longitude.values, []
    for e in amp.values:
        for cut in CUTS:
            inside = e >= cut
            n, lab = regions(inside)
            widest = max((np.unique(np.nonzero(lab == k)[1]).size for k in np.unique(lab[lab > 0])), default=0) * 360 / lon.size
            out.append((cut, 100 * (w * inside).sum() / w.sum(), n, widest))
    q = np.quantile(np.repeat(amp.values.reshape(-1), 1), [0.5, 0.75, 0.9, 0.95])
    return {"task": task, "rows": out, "quantiles": q}


def main() -> None:
    out, jobs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tasks = [(n, m, s) for s in (True, False) for n in FIELDS for m in (sys.argv[3:] or ct.MONTHS)]
    with ProcessPoolExecutor(jobs) as workers:
        done = list(workers.map(month, tasks))
    pd.set_option("display.width", 200)
    for s in (True, False):
        table = {}
        for n in FIELDS:
            mine = [d for d in done if d["task"][0] == n and d["task"][2] is s]
            g = pd.DataFrame([r for d in mine for r in d["rows"]], columns=["cut", "area %", "regions", "widest deg"]).groupby("cut")
            table[n] = g.agg({"area %": "mean", "regions": "mean", "widest deg": "median"}).round(1)
            print(n, "smoothed" if s else "raw", "quantiles 50/75/90/95 (m/s):", np.mean([d["quantiles"] for d in mine], axis=0).round(1))
        print(pd.concat(table, axis=1).to_string(), "\n")
    pd.to_pickle(done, out / f"thresholds_{'_'.join(sys.argv[3:]) or '2024'}.pkl")


if __name__ == "__main__":
    main()
