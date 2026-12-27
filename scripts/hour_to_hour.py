"""October 2024: from one step to the next, how much of an envelope stays, how far its peak goes, and what goes wrong. 1 h and 6 h, both fields.

PYTHONPATH=.:scripts python scripts/hour_to_hour.py
"""

from concurrent.futures import ProcessPoolExecutor

import candidate_tracks as ct
import numpy as np
import pandas as pd
from overlap_fields import arms

from waper.io.fields import load_v
from waper.tracking.packets import tracker
from waper.tracking.packets.linking import great_circle_km


def work(name):
    held = {}

    def keep(*a):
        held["a"] = a
        return ct._position(*a)

    tracker.link = keep
    v = load_v(
        ct.REPO / "datasets/era5_300hPa/1deg_hourly/v300_202410.nc",
        start="2024-10-01T00",
        coarsen=None,
    ).load()
    arms(1000.0)[name].tracks(v)
    m, _times, lat, lon, _s = held["a"]
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (lat.size, lon.size))
    out = []
    for step in (1, 6):
        same = []
        move = []
        lost = new = n = 0
        for k in range(24, len(m) - 24 - step, step):
            a, b = m[k], m[k + step]
            sa = np.bincount(a.basin[a.basin >= 0], weights=area[a.basin >= 0], minlength=len(a))
            sb = np.bincount(b.basin[b.basin >= 0], weights=area[b.basin >= 0], minlength=len(b))
            c, _ = ct.shared(a, b, area)
            to = c.argmax(1)
            fro = c.argmax(0)
            n += len(a)
            mutual = np.array([fro[to[i]] == i and c[i, to[i]] > 0 for i in range(len(a))])
            lost += (~mutual).sum()
            new += len(b) - mutual.sum()
            for i in np.flatnonzero(mutual):
                j = to[i]
                same.append(c[i, j] / (sa[i] + sb[j] - c[i, j]))
                move.append(great_circle_km(a.lon[i], a.lat[i], b.lon[j], b.lat[j]))
        same = np.array(same)
        move = np.array(move)
        days = (len(m) - 48) / 24
        out.append(
            {
                "field": name,
                "step h": step,
                "envelopes": n,
                "one-to-one %": 100 * (1 - lost / n),
                "gone per day": lost / days,
                "new per day": new / days,
                "overlap median %": 100 * np.median(same),
                "overlap<50% %": 100 * (same < 0.5).mean(),
                "move median km": np.median(move),
                "move p99 km": np.percentile(move, 99),
                "peak jumps >1000 km per day": (move > 1000).sum() / days,
            }
        )
        if step == 1:
            # what an hourly loss is: persistence and value of envelopes in their last hour
            pers = []
            val = []
            cov = []
            for k in range(24, len(m) - 25):
                a, b = m[k], m[k + 1]
                c, _ = ct.shared(a, b, area)
                to = c.argmax(1)
                fro = c.argmax(0)
                sa = np.bincount(
                    a.basin[a.basin >= 0], weights=area[a.basin >= 0], minlength=len(a)
                )
                for i in range(len(a)):
                    if not (c[i, to[i]] > 0 and fro[to[i]] == i):
                        pers.append(a.persistence[i])
                        val.append(a.value[i])
                        cov.append(c[i].sum() / sa[i])
            out[-1].update(
                {
                    "gone: height above saddle, median": np.median(pers),
                    "gone: amplitude median": np.median(val),
                    "gone: area still inside an envelope %": 100 * np.median(cov),
                }
            )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as p:
        r = [x for y in p.map(work, ("zonal, single", "monogenic, many")) for x in y]
    pd.set_option("display.width", 200)
    print(pd.DataFrame(r).round(2).T.to_string())
