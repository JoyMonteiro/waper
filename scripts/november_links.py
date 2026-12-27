"""How are the November packets that Joy reads as one wavetrain linked? Ratios only, no strengths.

    PYTHONPATH=.:scripts python scripts/november_links.py OUTDIR

For each pair of total-band markers present at the same hour (every 3 h): their distance, and
  valley : the highest level that joins them in the smoothed amplitude (4-neighbours, periodic in
           longitude), divided by the lower of the two maxima. 1 means no valley at all.
The tracker keeps two maxima apart when the lower one stands 5 m/s above that level.
Joy's groups are in GROUPS. Pairs are "same" (one group) or "different" (two groups). Written after
Joy's answer; exploration. The amplitudes themselves are not printed: Joy has not judged 12, 14, 16-18.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from compare_fields_april import km
from scipy.ndimage import label

GROUPS = {4: "A", 5: "A", 2: "B", 3: "B", 7: "B", 8: "B", 9: "B", 13: "B", 10: "C", 11: "C",
          15: "D"}


def joined_at(field: np.ndarray, a: tuple, b: tuple) -> float:
    """Highest level at which cells ``a`` and ``b`` are connected, by bisection to 0.05 m/s."""
    low, high = 0.0, float(min(field[a], field[b]))
    n = field.shape[1]
    while high - low > 0.05:
        mid = 0.5 * (low + high)
        parts, _ = label(np.concatenate([field, field], axis=1) >= mid)
        # periodic: a component of the doubled map may reach b directly or one turn later
        starts = {parts[a], parts[a[0], a[1] + n]}
        ends = {parts[b], parts[b[0], b[1] + n]}
        if (starts & ends) - {0}:
            low = mid
        else:
            high = mid
    return low


def main(out: Path) -> None:
    total = pd.read_pickle(out / "tracks.pkl")["total"].amplitude
    lat, lon = total.latitude.values, total.longitude.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    rows = rows[rows.track.isin(GROUPS) & (rows.time.dt.hour % 3 == 0)]
    pairs = []
    for time, g in rows.groupby("time"):
        field = total.sel(time=time).values
        cell = {m.track: (int(np.abs(lat - m.lat).argmin()), int(np.abs(lon - m.lon).argmin()))
                for m in g.itertuples()}
        where = g.set_index("track")
        for a, b in itertools.combinations(sorted(cell), 2):
            p, q = where.loc[a], where.loc[b]
            pairs.append({"a": a, "b": b, "km": float(km(p.lon, p.lat, q.lon, q.lat)),
                          "valley": joined_at(field, cell[a], cell[b])
                          / min(field[cell[a]], field[cell[b]]),
                          "same": GROUPS[a] == GROUPS[b]})
    table = pd.DataFrame(pairs)
    table.to_csv(out / "links.csv", index=False)
    each = table.groupby(["same", "a", "b"]).agg(hours=("km", lambda x: 3 * len(x)), km=("km", "median"),
                                                 nearest=("km", "min"), valley=("valley", "median"),
                                                 shallowest=("valley", "max"))
    print(each.round(2).to_string())
    near = table[table.km <= 6000]
    print("\npairs within 6000 km\n", near.groupby("same").agg(
        n=("km", "size"), km=("km", "median"), valley=("valley", "median"),
        q25=("valley", lambda x: x.quantile(0.25)), q75=("valley", lambda x: x.quantile(0.75))
    ).round(2).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
