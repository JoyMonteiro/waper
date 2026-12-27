"""October 2024: steps in which a track goes west or across latitudes faster than energy can, and whether it changed packets.

    PYTHONPATH=.:scripts python scripts/impossible_jumps.py MOVIEDIR

A step is impossible if in 6 h the track goes more than 500 km west (23 m/s) or more than 1000 km north or south (46 m/s).
Two peaks were there at once if a maximum lies within 500 km of the new place one step before, or within 500 km of the old place
one step after. If so, the label went from one peak to another that existed beside it. Otherwise the one peak moved or was replaced.
"""

import sys
from pathlib import Path

import candidate_tracks as ct
import numpy as np
import pandas as pd

from waper.tracking.packets.linking import LinkSettings, great_circle_km

NEAR = 500.0


def near(found, lon, lat) -> bool:
    return len(found) > 0 and bool((great_circle_km(found.lon, found.lat, lon, lat) <= NEAR).any())


def judge(steps: pd.DataFrame, markers, times) -> pd.DataFrame:
    at = {t: k for k, t in enumerate(pd.DatetimeIndex(times))}
    rows = []
    for ident, g in steps[~steps.coasted].sort_values("time").groupby("track_id"):
        for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples(), strict=True):
            if at[b.time] - at[a.time] != 1:
                continue
            east = ((b.lon - a.lon + 180) % 360 - 180) * 111.2 * np.cos(np.deg2rad((a.lat + b.lat) / 2))
            north = (b.lat - a.lat) * 111.2
            before, after = markers[at[a.time]], markers[at[b.time]]
            rows.append({"track": ident, "time": b.time, "from": f"{a.lon:.0f}E {a.lat:.0f}N", "to": f"{b.lon:.0f}E {b.lat:.0f}N", "west": east < -500,
                         "across": abs(north) > 1000, "new was there": near(before, b.lon, b.lat), "old stays": near(after, a.lon, a.lat)})
    return pd.DataFrame(rows)


def main() -> None:
    folder, table = Path(sys.argv[1]), {}
    for field, movie in (("zimin", "zimin"), ("monogenic", "monogenic")):
        got = pd.read_pickle(folder / f"{movie}.pkl")
        env, m = got["amplitude"], got["markers"]
        args = (m, env.time.values, env.latitude.values, env.longitude.values, LinkSettings(5.0, 60.0, 500.0, 12.0))
        for name, steps in (("position", ct._position(*args).steps), ("single", ct.single(*args).steps), ("many", ct.many(*args, km=1000.0, window=24.0).steps)):
            if (field, name) in (("zimin", "single"), ("monogenic", "many")) and len(steps) != len(got["steps"]):
                raise RuntimeError("these are not the tracks of the movie")
            d = judge(steps, m, env.time.values)
            bad = d[d.west | d.across]
            both = bad["new was there"] | bad["old stays"]
            table[f"{field}, {name}"] = {
                "steps": len(d), "impossible": len(bad), "west": bad.west.sum(), "north/south": bad.across.sum(), "tracks of 24 h+": int((d.groupby("track").size() >= 4).sum()),
                "of them with a jump": int(bad.track[bad.track.isin(d.groupby("track").size()[lambda n: n >= 4].index)].nunique()),
                "two peaks at once": both.sum(), "new peak was there before": bad["new was there"].sum(), "old peak still there after": bad["old stays"].sum()}
    print(pd.DataFrame(table).to_string())


if __name__ == "__main__":
    main()
