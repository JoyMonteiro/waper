"""Are the gaps that follow_regions bridges in ERA5 real pauses, or chance overlaps? Exploration, no mark.

    PYTHONPATH=.:scripts python scripts/region_gaps.py

12-18 October 2024, no motion vectors (dropped after test 1b).
  length  : hours in the week's tracks of 24 h or more, against the longest gap allowed.
  during  : what lies at the last maximum of a track that reached 20 m/s while it is missing.
  chance  : the last region of every ended track is offered the new regions of the right hour, and those of
            the same time of day 1, 2 or 3 days later: same region sizes, no shared history.
"""

from __future__ import annotations

import numpy as np
from follow_extrema import load
from follow_regions import describe, follow, mutual, shared


def main() -> None:
    v, lat, _ = load()
    cos = np.cos(np.deg2rad(lat))
    area = np.repeat(cos[:, None], v.shape[2], 1)
    for carry in (1, 2, 3, 4, 7, 12):
        result = follow(v, lat, None, carry)
        describe(f"gaps of up to {carry - 1} missing hours", result)
    maps, tables, tracks = result
    top, seen, gaps = {}, {}, []
    for k, now in enumerate(tracks):
        for b, t in enumerate(now):
            top[t] = max(top.get(t, 0), tables[k][b, 3])
            if t in seen and k - seen[t][0] > 1:
                gaps.append((t, *seen[t], k, b))
            seen[t] = (k, b)
    strong = [g for g in gaps if top[g[0]] >= 20]
    missing = np.array([g[3] - g[1] - 1 for g in strong])
    print(f"gaps in tracks that reach 20 m/s: {len(strong)}; missing hours 1: {(missing == 1).mean():.0%}, "
          f"2-3: {((missing > 1) & (missing < 4)).mean():.0%}, 4 or more: {(missing > 3).mean():.0%}")
    inside, km = [], []
    for _, k0, a, k, b in strong:
        i, j = np.rint(lat[0] - tables[k0][a, 1]).astype(int), int(tables[k0][a, 2])
        for h in range(k0 + 1, k):
            c = maps[h][i, j]
            inside.append(c >= 0 and tables[h][c, 0] == tables[k0][a, 0])
        dx = (tables[k][b, 2] - j + 180) % 360 - 180
        dy = tables[k][b, 1] - tables[k0][a, 1]
        km.append(111.2 * np.hypot(dx * np.cos(np.deg2rad(tables[k0][a, 1])), dy))
    print(f"while missing, its last maximum lies in a region of the same sign {np.mean(inside):.0%} of the time")
    print("maximum moves across a gap, km, median and 90th percentile:", np.percentile(km, [50, 90]).round())

    # Hourly joins only: which ended tracks find a new region, and which by chance?
    maps, tables, tracks = follow(v, lat, None, 1)
    fresh = [np.flatnonzero(~np.isin(now, tracks[k - 1])) if k else np.array([], int) for k, now in enumerate(tracks)]
    gone = [np.flatnonzero(~np.isin(now, tracks[k + 1])) for k, now in enumerate(tracks[:-1])]
    for lag in (2, 4, 7, 12):
        rates = []
        for later in (0, 24, 48, 72):
            found = total = 0
            for k in range(len(v) - 72 - 12):
                m = k + lag + later
                old, new = gone[k], fresh[m]
                old = old[tables[k][old, 3] >= 20]
                total += len(old)
                if len(old) and len(new):
                    o = shared(maps[k], maps[m], tables[k][:, 0], tables[m][:, 0], area)[np.ix_(old, new)]
                    found += len(mutual(o))
            rates.append(found / total)
        print(f"ended regions of 20 m/s or more with a mutual partner {lag} h later: {rates[0]:.1%}; "
              f"by chance (1, 2, 3 days later) {', '.join(f'{r:.1%}' for r in rates[1:])}")


if __name__ == "__main__":
    main()
