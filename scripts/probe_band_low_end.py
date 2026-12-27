"""Where should the band of the ``total_band`` trial start, if wavenumber-4 packets are real?

    PYTHONPATH=.:scripts python scripts/probe_band_low_end.py [--jobs N]

Development scenes, zoo seeds 0-99 and 12-18 April 2011 only. A band is (lowest n, lowest k):
total wavenumber n up to 24, then only zonal wavenumbers >= k, then the analytic signal in
longitude. Smoothing, markers and linking are those of ``Waper.track_packets``.

  1  amplitude at the centre of a 35 m/s packet, after T21 (no time smoothing); the smaller of
     two phases (a crest at the centre, v = 0 at the centre)
  2  zoo and judged scenes for each band
  3  zoo, band (4, 0), with zonal wavenumbers 1-3 or 4-5 of the *noise* removed from the input
  4  April 2011: share of the variance of v at 20-80N by zonal wavenumber

The zoo's noise is rebuilt here as it was before its recalibration of 2026-12-24. Run this at the
commit that added it; later the rebuilt noise is not the one in the scenes.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from probe_amplitude_ripple import REPO, default_config, field_of, load_v

from waper.evaluation.matching import match
from waper.evaluation.metrics import pool, score
from waper.evaluation.packet import PacketTracker
from waper.synthetic.backgrounds import red_noise
from waper.synthetic.scenarios import CATALOGUE, build, random_scene
from waper.tracking.packets import amplitude, tracker

BANDS = [(4, 0), (5, 0), (6, 0), (4, 2), (4, 3), (4, 4)]


@dataclasses.dataclass(frozen=True)
class Band:
    n_min: int
    k_min: int
    n_max: int = 24
    truncation: int = 42

    def compute(self, v):
        globe = amplitude._Globe.for_grid(v.latitude.values, v.longitude.values)
        sh = globe.transform(self.truncation)
        keep = (sh.l >= self.n_min) & (sh.l <= self.n_max) & (sh.m >= self.k_min)
        k = np.fft.fftfreq(v.sizes["longitude"])
        out = [np.abs(np.fft.ifft(np.fft.fft(
            globe.from_grid @ sh.synth(globe.analyse(f, self.truncation) * keep), axis=-1
        ) * (1 + np.sign(k)), axis=-1)) for f in v.values]
        return v.copy(data=np.stack(out))


_package_field = tracker.make_field


def _make_field(name, **kw):
    if name.startswith("band:"):
        return Band(*map(int, name.split(":")[1:]))
    return _package_field(name, **kw)


tracker.make_field = _make_field  # only in this process and its workers


def packet_amplitude() -> pd.DataFrame:
    lat, lon = np.arange(89.5, 0, -1.0), np.arange(360.0)
    rows = []
    for k, half_width in ((4, 40), (5, 30), (7, 30)):
        for lat0 in (35.5, 50.5, 60.5):
            row = {"k": k, "half-width": half_width, "lat": lat0}
            for band in BANDS:
                centre = []
                for phase in (0, 90):
                    v = 35 * np.exp(-np.log(2) * ((lat[:, None] - lat0) / 10) ** 2
                                    - np.log(2) * ((lon - 180) / half_width) ** 2) * np.cos(
                        np.deg2rad(k * (lon - 180) + phase))
                    e = amplitude.smooth(Band(*band).compute(field_of(v, lat)), "t21", 0)[0]
                    centre.append(float(e.sel(latitude=lat0, longitude=180)))
                row[str(band)] = f"{min(centre):.1f}"
            rows.append(row)
    return pd.DataFrame(rows)


def zonal_wavenumber(lineages: pd.DataFrame) -> pd.Series:
    """k of each packet: neighbouring crests and troughs are 180/k degrees apart."""
    def spacing(lon):
        gaps = np.diff(np.sort(lon), append=np.min(lon) + 360.0)
        return gaps.min() if len(lon) > 1 else np.nan

    gaps = lineages.groupby(["packet_id", "time"]).lon.apply(spacing)
    return (180.0 / gaps).groupby("packet_id").median()


def run(task):
    label, band, removed = task
    scenario, variant = label.split("/")
    scene = random_scene(int(variant)) if scenario == "zoo" else build(scenario, variant)
    v = scene.v
    if removed:
        hours = (v.time.values - v.time.values[0]) / np.timedelta64(1, "h")
        noise = red_noise(hours, np.abs(v.latitude.values), v.longitude.values,
                          rms=scene.meta["noise_rms"], seed=int(variant))
        f = np.fft.rfft(noise, axis=-1)
        k = np.arange(f.shape[-1])
        part = np.fft.irfft(f * ((k >= removed[0]) & (k <= removed[1])), n=v.sizes["longitude"])
        v = v - part.astype(v.dtype)
    track = PacketTracker(dataclasses.replace(default_config(),
                                              amplitude_field=f"band:{band[0]}:{band[1]}"))
    if float(v.latitude.max()) < 0:
        track = track.mirrored()
    try:
        out = track.run(v)
        result = score(scene.truth, out)
    except ValueError as error:
        return task, {"error": str(error)}, []
    shares = []
    if scenario == "zoo":
        pairs = match(scene.truth, out).pairs
        best = pairs[pairs.scored].groupby(["packet_id", "track_id"]).size()
        need = scene.truth.packets
        need = need[need.detectable & ~need.dont_care].groupby("packet_id").size()
        share = (best.groupby("packet_id").max() / need).reindex(need.index).fillna(0.0)
        k = zonal_wavenumber(scene.truth.lineages)
        shares = [(float(k.get(p, np.nan)), float(share[p])) for p in need.index]
    return task, result, shares


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    jobs = parser.parse_args().jobs
    from benchmarks.bars import check

    pd.set_option("display.width", 250, "display.max_colwidth", 250)
    print("\n== 1\n" + packet_amplitude().to_string(index=False), flush=True)
    scenes = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants
              if not v.startswith("0.25deg")]  # these only cost time
    zoo = [f"zoo/{s}" for s in range(100)]
    tasks = [(x, b, None) for b in BANDS for x in scenes + zoo]
    tasks += [(x, (4, 0), r) for r in ((1, 3), (4, 5)) for x in zoo]
    with ProcessPoolExecutor(jobs) as workers:
        done = {t: (s, shares) for t, s, shares in workers.map(run, tasks, chunksize=8)}
    for title, runs in (("2", [(b, None) for b in BANDS]),
                        ("3", [((4, 0), r) for r in (None, (1, 3), (4, 5))])):
        rows = []
        for band, removed in runs:
            z = pool(done[x, band, removed][0] for x in zoo)
            low = np.array([s for x in zoo for k, s in done[x, band, removed][1] if k < 5.5])
            row = {"band": band, "noise k removed": removed,
                   **{m: round(z[m], 3) for m in ("idf1", "track_pod", "track_far")},
                   "false": z["_false_tracks"], "surplus": z["fragmentation"],
                   "weld": round(z["weld_rate"], 3),
                   "POD k<5.5": f"{np.mean(low >= 0.5):.3f} of {len(low)}"}
            if title == "2":
                missed = []
                for x in scenes:
                    scenario, variant = x.split("/")
                    twin = CATALOGUE[scenario].twins.get(variant)
                    twin_score = done.get((f"{scenario}/{twin}", band, None), (None,))[0] if twin else None
                    if twin and "/" in twin:
                        twin_score = done[twin, band, None][0]
                    if check(x, done[x, band, None][0], twin_score)["passed"] is False:
                        missed.append(x.removesuffix("/default"))
                row["n missed"], row["missed"] = len(missed), " ".join(missed)
            rows.append(row)
        print(f"\n== {title}\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    v = load_v(REPO / "datasets/forecast_bust_hourly.nc", start="2011-04-12T00",
               end="2011-04-18T23").isel(time=slice(0, None, 6))
    v = v.where((v.latitude >= 20) & (v.latitude <= 80), drop=True)
    power = (np.abs(np.fft.rfft(v.values, axis=-1)) ** 2
             * np.cos(np.deg2rad(v.latitude.values))[None, :, None]).sum((0, 1))[1:]
    print("\n== 4\n", {f"k{a}-{b}": round(float(power[a - 1:b].sum() / power.sum()), 3)
                       for a, b in ((1, 3), (4, 5), (6, 8), (9, 24))})


if __name__ == "__main__":
    main()
