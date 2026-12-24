"""What separates the April 2011 packets Joy accepts (10, 12, 17) from those Joy doubts (18, 19, 20)?

    PYTHONPATH=.:scripts python scripts/describe_april_packets.py FIELDS_DIR

FIELDS_DIR is the output of ``compare_fields_april.py``. No tracker is run. For each total-band
packet of 24 h or more, over its marker hours:
  crests : centres of v of alternating sign in a row along the latitude of the marker (v averaged
           over +-5 degrees of latitude), counting outwards from the marker for as long as the
           next one reaches 10 m/s (also 15) and is at most 60 degrees of longitude away.
  own    : smoothed total-band amplitude at the marker, m/s.
  zonal  : smoothed zonal amplitude there, m/s.
  ownw   : own x cos(latitude) / cos(45), i.e. the weight applied to the finished track (added after the
           first run).
  speed  : least-squares eastward speed of the marker, m/s.
Definitions written before the first run; the comparison is post hoc, with six packets.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from compare_fields_april import load

JOY = {10: "rwp", 12: "rwp", 17: "rwp", 18: "doubtful", 19: "doubtful", 20: "doubtful"}


def crests(band: np.ndarray, start: int, floor: float, reach: int = 60) -> int:
    """Alternating extrema around index ``start`` of a periodic 1-degree row."""
    n = band.size
    row = np.roll(band, n // 2 - start)
    sign = np.sign(row)
    edges = np.flatnonzero(np.diff(sign) != 0) + 1
    runs = np.split(np.arange(n), edges)
    peak = [r[np.abs(row[r]).argmax()] for r in runs]
    here = next(i for i, r in enumerate(runs) if n // 2 in r)
    strong = [abs(row[p]) >= floor for p in peak]
    # the marker may sit in a weak gap next to a crest
    if not strong[here]:
        sides = [i for i in (here - 1, here + 1) if 0 <= i < len(runs) and strong[i]
                 and abs(peak[i] - n // 2) <= reach]
        if not sides:
            return 0
        here = min(sides, key=lambda i: abs(peak[i] - n // 2))
    count = 1
    for step in (-1, 1):
        i = here
        while 0 <= i + step < len(runs) and strong[i + step] and abs(
                peak[i + step] - peak[i]) <= reach:
            count, i = count + 1, i + step
    return count


def main(folder: Path) -> None:
    v = load()
    lat, lon = v.latitude.values, v.longitude.values
    hours = pd.read_csv(folder / "hours_total.csv", parse_dates=["time"])
    life = pd.read_csv(folder / "packets_total.csv").set_index("track")
    out = []
    for track, g in hours[hours.track.isin(life.index)].groupby("track"):
        g = g.sort_values("time")
        n10, n15 = [], []
        for m in g.itertuples():
            k = int((m.time - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
            row = v.values[k][np.abs(lat - m.lat) <= 5].mean(axis=0)
            col = int(np.abs(lon - m.lon).argmin())
            n10.append(crests(row, col, 10.0))
            n15.append(crests(row, col, 15.0))
        t = (g.time - g.time.iloc[0]).dt.total_seconds().values
        x = np.rad2deg(np.unwrap(np.deg2rad(g.lon.values)))
        speed = np.polyfit(t, x, 1)[0] * 111195 * np.cos(np.deg2rad(g.lat.mean()))
        out.append({"track": track, "joy": JOY.get(track, ""), "zonal field": life.fate[track],
                    "lat": round(g.lat.median()), "hours": life.hours[track],
                    "crests10": np.median(n10), "3+ share10": round(np.mean(np.array(n10) >= 3), 2),
                    "crests15": np.median(n15), "3+ share15": round(np.mean(np.array(n15) >= 3), 2),
                    "own": round(g.own.median(), 1), "zonal": round(g.other.median(), 1),
                    "ownw": round((g.own * np.cos(np.deg2rad(g.lat))).median()
                                  / np.cos(np.pi / 4), 1),
                    "wind": round(g.wind.median()), "speed": round(speed, 1)})
    table = pd.DataFrame(out).sort_values(["joy", "track"], ascending=[False, True])
    print(table.to_string(index=False))
    print("\nby own :", *table.sort_values("own", ascending=False).track)
    print("by ownw:", *table.sort_values("ownw", ascending=False).track)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
