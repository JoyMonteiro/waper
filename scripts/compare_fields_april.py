"""Which real packets does the zonal amplitude field lose or cut short? 12-18 April 2011, hourly, NH.

    PYTHONPATH=.:scripts python scripts/compare_fields_april.py OUTDIR

The same tracker (``Waper.track_packets`` with its defaults, 20-75N) on two amplitude fields:
  zonal : zonal wavenumbers 3-11, analytic signal in longitude (Zimin et al. 2003)
  total : total wavenumbers 4-24, analytic signal in longitude (a trial, not in the package)
There is no truth here. The total-band tracks are a reference that is known to break packets and to
make false tracks, so the comparison is also made the other way round.

Rules, written before the first run:
  packet    : a track of the reference field with markers over at least 24 h.
  followed  : at that hour a marker of the other field is paired with it, one to one, with the
              least total distance and no pair farther apart than 1500 km (also 1000 and 2000).
  not followed, weak     : the other field is below its 14 m/s floor at the marker (no basin);
  not followed, absorbed : the place belongs to the basin of another marker.
  lost      : followed for less than 20% of its hours.
  cut short : not lost, and the first or last followed hour is 12 h or more inside its life.
  broken    : neither, but followed by two or more tracks for 6 h or more each.
  kept      : the rest.
Strength of the wind itself, free of either field: the largest |v| within 1000 km of the marker.
Tilt: direction of the wavevector over 800 km (``calibrate_zoo_tilt.py``), positive poleward.
"""

from __future__ import annotations

import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from probe_amplitude_ripple import default_config
from scipy.optimize import linear_sum_assignment

from waper.io.fields import load_v
from waper.tracking.packets.amplitude import Monogenic, _gaussian
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
FIELDS = {"zonal": "zimin_zonal", "total": "total_band"}
HOUR = np.timedelta64(1, "h")


def load():
    return load_v(REPO / "datasets/forecast_bust_hourly.nc", start="2011-04-12T00",
                  end="2011-04-18T23")


def run(name: str):
    return track_packets(load(), dataclasses.replace(default_config(),
                                                     amplitude_field=FIELDS[name]))


def km(lon1, lat1, lon2, lat2):
    a, b, d = np.deg2rad(lat1), np.deg2rad(lat2), np.deg2rad(np.subtract(lon1, lon2))
    h = np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(d / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def tilt_of(v) -> np.ndarray:
    lat, lon = v.latitude.values, v.longitude.values
    parts = [np.stack([g.from_grid @ x for x in (b**2 - a**2, -2 * a * b)])
             for g, _, a, b in Monogenic()._parts(v)]
    c, s = (_gaussian(x, lat, lon, 800.0) for x in np.stack(parts, axis=1))
    return np.rad2deg(0.5 * np.arctan2(s, c))


def hourly(ref, other, v, tilt, gate: float) -> pd.DataFrame:
    """One row per marker of ``ref`` and hour: the track of ``other`` that follows it, or why none."""
    lat, lon = v.latitude.values, v.longitude.values
    y, x = np.meshgrid(lat, lon, indexing="ij")
    rows = []
    theirs = dict(iter(other.steps[~other.steps.coasted].groupby("time")))
    for time, mine in ref.steps[~ref.steps.coasted].groupby("time"):
        k = int((time - pd.Timestamp(v.time.values[0])) / pd.Timedelta("1h"))
        near = theirs.get(time)
        pair = {}
        if near is not None:
            d = km(mine.lon.values[:, None], mine.lat.values[:, None], near.lon.values,
                   near.lat.values)
            i, j = linear_sum_assignment(np.where(d <= gate, d, 1e6))
            pair = {a: (int(near.track_id.iloc[b]), d[a, b]) for a, b in zip(i, j, strict=True)
                    if d[a, b] <= gate}
        for n, m in enumerate(mine.itertuples()):
            row, col = np.abs(lat - m.lat).argmin(), np.abs(lon - m.lon).argmin()
            by, distance = pair.get(n, (0, np.nan))
            owner = int(other.basins.values[k, row, col])
            rows.append({
                "track": m.track_id, "time": time, "lon": m.lon, "lat": m.lat, "by": by, "km": distance,
                "state": "followed" if by else ("absorbed" if owner else "weak"),
                "own": m.amplitude, "other": float(other.amplitude.values[k, row, col]),
                "wind": float(np.abs(v.values[k])[km(x, y, m.lon, m.lat) <= 1000].max()),
                "tilt": tilt[k, row, col]})
    return pd.DataFrame(rows)


def packets(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for track, g in rows.groupby("track"):
        g = g.sort_values("time")
        hours = (g.time.iloc[-1] - g.time.iloc[0]) / pd.Timedelta("1h")
        if hours < 24:
            continue
        f = g[g.state == "followed"]
        late = early = np.nan
        if len(f):
            late = (f.time.iloc[0] - g.time.iloc[0]) / pd.Timedelta("1h")
            early = (g.time.iloc[-1] - f.time.iloc[-1]) / pd.Timedelta("1h")
        by = f.by.value_counts()
        share = len(f) / len(g)
        fate = ("lost" if share < 0.2 else "cut short" if max(late, early) >= 12
                else "broken" if (by >= 6).sum() > 1 else "kept")
        out.append({
            "track": track, "fate": fate, "start": g.time.iloc[0].strftime("%d %Hz"), "hours": hours,
            "from": f"{g.lon.iloc[0]:.0f}E {g.lat.iloc[0]:.0f}N",
            "to": f"{g.lon.iloc[-1]:.0f}E {g.lat.iloc[-1]:.0f}N", "followed": round(share, 2),
            "late": late, "early": early, "by": " ".join(str(b) for b, n in by.items() if n >= 6),
            "weak h": int((g.state == "weak").sum()), "absorbed h": int((g.state == "absorbed").sum()),
            "lat": round(g.lat.median()), "wind": round(g.wind.median()),
            "own": round(g.own.median(), 1), "other": round(g.other.median(), 1),
            "|tilt|": round(g.tilt.abs().median()), "tilt": round(g.tilt.median())})
    return pd.DataFrame(out)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    v = load()
    with ProcessPoolExecutor(2) as workers:
        tracks = dict(zip(FIELDS, workers.map(run, FIELDS), strict=True))
    tilt = tilt_of(v)
    pd.to_pickle(tracks, out / "tracks.pkl")
    for name, t in tracks.items():
        life = t.steps.groupby("track_id").time.agg(lambda x: (x.max() - x.min()) / pd.Timedelta("1h"))
        print(f"{name}: {life.size} tracks, {(life >= 24).sum()} of 24 h or more, "
              f"{(life >= 48).sum()} of 48 h or more; {(~t.steps.coasted).sum()} marker hours")
    for ref, other in (("total", "zonal"), ("zonal", "total")):
        for gate in (1500, 1000, 2000):
            rows = hourly(tracks[ref], tracks[other], v, tilt, gate)
            p = packets(rows)
            use = rows[rows.track.isin(p.track)]
            print(f"\n== {ref} packets followed by {other}, pairs within {gate} km: "
                  f"{p.fate.value_counts().to_dict()}; hours {use.state.value_counts().to_dict()}")
            if gate != 1500:
                continue
            rows.to_csv(out / f"hours_{ref}.csv", index=False)
            p.to_csv(out / f"packets_{ref}.csv", index=False)
            print(p.sort_values("hours", ascending=False).to_string(index=False))
            print("\nhours by tilt and latitude: share followed, weak, absorbed; other/own amplitude")
            for key, bins in (("tilt", [0, 15, 30, 90]), ("lat", [20, 35, 45, 55, 75])):
                x = use.tilt.abs() if key == "tilt" else use.lat
                g = use.assign(ratio=use.other / use.own).groupby(pd.cut(x, bins, right=False), observed=True)
                print(pd.concat([g.size().rename("hours"), g.track.nunique().rename("packets"),
                                 g.state.value_counts(normalize=True).unstack(fill_value=0).round(2),
                                 g.ratio.median().round(2)], axis=1).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
