"""Does removing the slow part of zonal waves 1-3 let the total-band field keep n = 4-24?

    PYTHONPATH=.:scripts python scripts/probe_slow_planetary.py [--jobs N]

Before the amplitude is taken, v loses  v_slow = running mean over W days of its zonal waves 1-3
(the window is cut at the ends of the record). It keeps every zonal wave >= 4, and whatever part of
waves 1-3 changes within W. Then n = 4-24 and the analytic signal in longitude, as before. Ladder of W:
  none    : nothing removed
  record  : the mean over the whole record (only what is stationary)
  10, 5, 3: days
  all     : waves 1-3 removed entirely

Criteria, fixed before the first run. A window works if
  a  zoo: IDF1 >= 0.85, track POD >= 0.90, track FAR <= 0.20 (bars of plan §6, development seeds);
  b  S29 passes, and no judged scene that passes with "none" is lost;
  c  a moving wavenumber-4 packet at 51N keeps 95% of the amplitude it has with "none";
  d  so does a moving packet whose axis is tilted by 60 degrees.
Reported without a bar: the same two packets when they do not move, and real data.

Development data only: zoo seeds 0-99, April 12-18 2011, ERA5 November-December 2024 (NH).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from probe_amplitude_ripple import REPO, default_config, load_v
from probe_band_low_end import Band
from scipy.ndimage import maximum_filter

from waper.evaluation.metrics import pool, score
from waper.evaluation.packet import PacketTracker
from waper.synthetic.scenarios import CATALOGUE, build, random_scene
from waper.tracking.packets import amplitude, tracker

WINDOWS = ("none", "record", "10", "5", "3", "all")
MS_TO_DEG_PER_DAY = 86.4 / amplitude.KM_PER_DEG


def slow_part(v: xr.DataArray, window: str) -> np.ndarray:
    """Zonal waves 1-3 of v, averaged over the window."""
    f = np.fft.rfft(v.values, axis=-1)
    f[..., 0] = 0
    f[..., 4:] = 0
    if window != "all":
        days = (v.time.values - v.time.values[0]) / np.timedelta64(1, "D")
        reach = np.inf if window == "record" else float(window) / 2
        inside = (np.abs(days[:, None] - days[None]) <= reach + 1e-9).astype(float)
        f = np.tensordot(inside / inside.sum(1, keepdims=True), f, axes=(1, 0))
    return np.fft.irfft(f, n=v.sizes["longitude"], axis=-1)


@dataclasses.dataclass(frozen=True)
class SlowRemoved:
    window: str

    def compute(self, v: xr.DataArray) -> xr.DataArray:
        if self.window != "none":
            v = v.copy(data=v.values - slow_part(v, self.window))
        return Band(4, 0).compute(v)


_previous = tracker.make_field


def _make_field(name, **kw):
    return SlowRemoved(name[5:]) if name.startswith("slow:") else _previous(name, **kw)


tracker.make_field = _make_field  # only in this process and its workers


def run(task):
    label, window = task
    scenario, variant = label.split("/")
    scene = random_scene(int(variant)) if scenario == "zoo" else build(scenario, variant)
    track = PacketTracker(dataclasses.replace(default_config(), amplitude_field=f"slow:{window}"))
    if float(scene.v.latitude.max()) < 0:
        track = track.mirrored()
    try:
        return task, score(scene.truth, track.run(scene.v))
    except ValueError as error:
        return task, {"error": str(error)}


def scenes_table(jobs: int) -> pd.DataFrame:
    from benchmarks.bars import check

    scenes = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants
              if not v.startswith("0.25deg")]  # these only cost time
    zoo = [f"zoo/{s}" for s in range(100)]
    with ProcessPoolExecutor(jobs) as workers:
        done = dict(workers.map(run, [(x, w) for w in WINDOWS for x in scenes + zoo], chunksize=4))
    rows, before = [], None
    for w in WINDOWS:
        missed, judged = set(), 0
        for x in scenes:
            scenario, variant = x.split("/")
            twin = CATALOGUE[scenario].twins.get(variant)
            passed = check(x, done[x, w], done[twin, w] if twin else None)["passed"]
            judged += passed is not None
            if passed is False:
                missed.add(x.removesuffix("/default"))
        before = missed if before is None else before
        z = pool(done[x, w] for x in zoo)
        rows.append({"window": w, "idf1": round(z["idf1"], 3), "pod": round(z["track_pod"], 3),
                     "far": round(z["track_far"], 3), "false": z["_false_tracks"],
                     "surplus": z["fragmentation"], "weld": round(z["weld_rate"], 3),
                     "passed": f"{judged - len(missed)}/{judged}",
                     "gained": " ".join(sorted(before - missed)),
                     "lost": " ".join(sorted(missed - before))})
    print("missed with none:", " ".join(sorted(before)))
    return pd.DataFrame(rows)


def packet(lat0, amp, wavelength, along_sd, across_sd, tilt, c_g, c_p) -> xr.DataArray:
    """15 days of one packet. Lengths in degrees of arc; its axis is turned by ``tilt``."""
    lat, lon = np.arange(88.75, 0, -2.5), np.arange(0, 360, 2.5)
    days = np.arange(0, 15.01, 0.25)
    t, y, x = np.meshgrid(days, lat, lon, indexing="ij")
    squeeze, a = np.cos(np.deg2rad(lat0)), np.deg2rad(tilt)
    dx = ((x - 180 - c_g * MS_TO_DEG_PER_DAY / squeeze * (t - 7.5) + 180) % 360 - 180) * squeeze
    dy = y - lat0
    along, across = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    # zonal phase speed c_p seen from the packet centre
    phase = 2 * np.pi / wavelength * (
        along + np.cos(a) * (c_g - c_p) * MS_TO_DEG_PER_DAY * (t - 7.5))
    v = amp * np.exp(-0.5 * (along / along_sd) ** 2 - 0.5 * (across / across_sd) ** 2)
    time = np.datetime64("2000-01-01", "ns") + (days * 24).astype("timedelta64[h]")
    return xr.DataArray(v * np.cos(phase), dims=amplitude.DIMS,
                        coords={"time": time, "latitude": lat, "longitude": lon})


def packets_table() -> pd.DataFrame:
    """Smallest value over days 5-10 of the highest amplitude, before smoothing."""
    rows = []
    half = 1 / np.sqrt(2 * np.log(2))  # half-width at half height to standard deviation
    for lat0 in (36.25, 51.25, 61.25):
        c = np.cos(np.deg2rad(lat0))
        for name, c_g, c_p in (("moving", 20, -6), ("still", 0, 0)):
            rows.append((f"k 4, {lat0:.0f}N, {name}",
                         packet(lat0, 35, 90 * c, 40 * c * half, 10 * half, 0, c_g, c_p)))
    for tilt in (45, 60):
        for name, c_g, c_p in (("moving", 22, 8), ("still", 0, 0)):
            rows.append((f"tilt {tilt}, {name}", packet(45, 30, 30, 18, 7, tilt, c_g, c_p)))
    out = []
    for name, v in rows:
        row = {"packet": name}
        for w in WINDOWS:
            e = SlowRemoved(w).compute(v).values[20:41]
            row[w] = round(float(e[:, (v.latitude > 10) & (v.latitude < 80)].max((1, 2)).min()), 1)
        out.append(row)
    return pd.DataFrame(out)


def real_table() -> pd.DataFrame:
    """Variance shares at 20-80 degrees, and strong extrema of v that the amplitude misses."""
    april = load_v(REPO / "datasets/forecast_bust_hourly.nc", start="2011-04-12T00",
                   end="2011-04-18T23").isel(time=slice(0, None, 6))
    era5 = REPO / "datasets/era5_300hPa/1deg_hourly"
    winter = xr.concat([load_v(era5 / f"v300_2024{m}.nc", coarsen=None).isel(
        time=slice(0, None, 6)) for m in (11, 12)], "time")
    zoo = [random_scene(s).v for s in range(100)]
    out = []
    for name, fields in (("April 12-18 2011", [april]), ("Nov-Dec 2024", [winter]),
                         ("zoo, 100 scenes", zoo)):
        total, share = 0.0, dict.fromkeys(WINDOWS[1:], 0.0)
        for v in fields:
            rows = (np.abs(v.latitude.values) >= 20) & (np.abs(v.latitude.values) <= 80)
            area = np.cos(np.deg2rad(v.latitude.values[rows]))[None, :, None]
            eddy = v.values[:, rows] - v.values[:, rows].mean(-1, keepdims=True)
            total += float((eddy**2 * area).sum())
            for w in share:
                share[w] += float((slow_part(v, w)[:, rows] ** 2 * area).sum())
        row = {"data": name, **{f"k1-3 {w}": f"{x / total:.1%}" for w, x in share.items()}}
        if len(fields) == 1:
            v = fields[0]
            a = np.abs(v.values)
            peak = np.stack([x == maximum_filter(x, size=(9, 13), mode=("nearest", "wrap"))
                             for x in a]) & (a >= 20)
            rows = (v.latitude.values >= 25) & (v.latitude.values <= 75)
            peak &= rows[None, :, None]
            for w in WINDOWS:
                e = SlowRemoved(w).compute(v).values
                row[f"E<|v|/2 {w}"] = f"{(e[peak] < a[peak] / 2).mean():.1%}"
        out.append(row)
    return pd.DataFrame(out).set_index("data").T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    parser.add_argument("--part", choices=("scenes", "packets", "real"), action="append")
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    parts = {"packets": packets_table, "real": real_table,
             "scenes": lambda: scenes_table(args.jobs)}
    for name in args.part or parts:
        print(f"\n== {name}\n{parts[name]().to_string()}", flush=True)


if __name__ == "__main__":
    main()
