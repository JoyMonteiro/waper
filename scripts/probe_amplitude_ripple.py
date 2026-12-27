"""Why packet tracks break at Gate G2: the monogenic amplitude follows the phase of the wave.

    python scripts/probe_amplitude_ripple.py OUTDIR [--jobs N]

Development scenes and zoo seeds 0-99 only; real data 12-18 April 2011 only.

Fields compared, all with the smoothing, markers and linking of ``Waper.track_packets``:
  monogenic   : v limited to total wavenumber n in the band; sqrt(f^2 + |grad chi|^2). Default.
  zimin_zonal : v limited to zonal wavenumber 3-11; |analytic signal in longitude|
  total_band  : v limited to total wavenumber n in the band, then |analytic signal in longitude|.
                A trial. It is not part of the package.

Tables:
  1  range of the amplitude along the axis of a wave whose true amplitude is 30 m/s everywhere
  2  peak of a 30 m/s packet whose axis is tilted
  3  April 2011: share of extrema of |v| >= 20 m/s where the amplitude is below |v| / 2
  4  the benchmark: scenes passed and pooled score of the development zoo
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import maximum_filter

from waper.evaluation.legacy import default_config
from waper.evaluation.metrics import pool, score
from waper.evaluation.packet import PacketTracker
from waper.io.fields import load_v
from waper.synthetic.scenarios import CATALOGUE, build, random_scene
from waper.tracking.packets import amplitude, tracker

REPO = Path(__file__).resolve().parents[1]


@dataclasses.dataclass(frozen=True)
class TotalBand:
    """Band-pass in total wavenumber, then the analytic signal along latitude circles."""

    total_wavenumbers: tuple[int, int] = (4, 24)
    truncation: int = 42

    def compute(self, v: xr.DataArray) -> xr.DataArray:
        globe = amplitude._Globe.for_grid(v.latitude.values, v.longitude.values)
        sh = globe.transform(self.truncation)
        keep = (sh.l >= self.total_wavenumbers[0]) & (sh.l <= self.total_wavenumbers[1])
        k = np.fft.fftfreq(v.sizes["longitude"])
        out = [np.abs(np.fft.ifft(np.fft.fft(
            globe.from_grid @ sh.synth(globe.analyse(f, self.truncation) * keep), axis=-1
        ) * (1 + np.sign(k)), axis=-1)) for f in v.values]
        return v.copy(data=np.stack(out))


_package_field = tracker.make_field


def _make_field(name, **kw):
    if name == "total_band":
        return TotalBand(tuple(kw["total_wavenumbers"]), kw["truncation"])
    return _package_field(name, **kw)


tracker.make_field = _make_field  # only in this process and its workers
FIELDS = {"monogenic": amplitude.Monogenic(), "zimin_zonal": amplitude.ZiminZonal(),
          "total_band": TotalBand()}
RUNS = {
    "monogenic (default)": {},
    **{f"monogenic, persistence {h}": {"marker_persistence": float(h)} for h in (2, 3, 4, 6, 8)},
    "monogenic, T15": {"spatial_smoothing": "t15"},
    "monogenic, T12": {"spatial_smoothing": "t12"},
    "monogenic, n 6-24": {"monogenic_wavenumbers": (6, 24)},
    "zimin_zonal": {"amplitude_field": "zimin_zonal"},
    "zimin_zonal, k 3-15": {"amplitude_field": "zimin_zonal", "envelope_wavenumbers": (3, 15)},
    "zimin_zonal, k 3-24": {"amplitude_field": "zimin_zonal", "envelope_wavenumbers": (3, 24)},
    "total_band": {"amplitude_field": "total_band"},
    "total_band, persistence 8": {"amplitude_field": "total_band", "marker_persistence": 8.0},
    "total_band, n 6-24": {"amplitude_field": "total_band", "monogenic_wavenumbers": (6, 24)},
}


def field_of(values: np.ndarray, lat: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values[None], dims=amplitude.DIMS, coords={
        "time": [np.datetime64("2000-01-01", "ns")], "latitude": lat,
        "longitude": np.arange(360.0)})


def steady_wave(k: int, half_height: float) -> pd.Series:
    lat = np.arange(89.5, 0, -1.0)
    v = field_of(30 * np.exp(-np.log(2) * ((lat[:, None] - 50) / half_height) ** 2)
                 * np.cos(np.deg2rad(k * np.arange(360.0)))[None], lat)
    row = {"k": k, "half-height": half_height}
    for name, f in FIELDS.items():
        e = amplitude.smooth(f.compute(v), "t21", 0)[0].sel(latitude=50.5)
        row[name] = f"{float(e.min()):.1f}-{float(e.max()):.1f}"
    return pd.Series(row)


def tilted_packet(tilt: float) -> pd.Series:
    lat = np.arange(89.5, 0, -1.0)
    y, x = np.meshgrid(lat, np.arange(360.0), indexing="ij")
    dx, dy, a = (x - 180) * np.cos(np.deg2rad(45)), y - 45, np.deg2rad(tilt)
    along, across = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    v = field_of(30 * np.exp(-(along**2) / 648 - across**2 / 98) * np.cos(np.pi / 15 * along), lat)
    inner = (lat > 5) & (lat < 85)
    return pd.Series({"axis tilt": tilt, **{
        n: round(float(f.compute(v).values[0, inner].max()), 1) for n, f in FIELDS.items()}})


def april() -> pd.Series:
    v = load_v(REPO / "datasets/forecast_bust_hourly.nc", start="2011-04-12T00",
               end="2011-04-18T23").isel(time=slice(0, None, 6))
    a = np.abs(v.values)
    rows = (v.latitude.values >= 25) & (v.latitude.values <= 75)
    peak = np.stack([x == maximum_filter(x, size=(9, 13), mode=("nearest", "wrap")) for x in a])
    peak &= (a >= 20) & rows[None, :, None]
    return pd.Series({"extrema": int(peak.sum()), **{
        n: round(float((f.compute(v).values[peak] < a[peak] / 2).mean()), 3)
        for n, f in FIELDS.items()}})


def run(task):
    label, name = task
    scenario, variant = label.split("/")
    scene = random_scene(int(variant)) if scenario == "zoo" else build(scenario, variant)
    track = PacketTracker(dataclasses.replace(default_config(), **RUNS[name]))
    if float(scene.v.latitude.max()) < 0:
        track = track.mirrored()
    try:
        return task, score(scene.truth, track.run(scene.v))
    except ValueError as error:
        return task, {"error": str(error)}


def benchmark(jobs: int) -> pd.DataFrame:
    from benchmarks.bars import check

    scenes = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants
              if not v.startswith("0.25deg")]  # these only cost time
    zoo = [f"zoo/{s}" for s in range(100)]
    with ProcessPoolExecutor(jobs) as pool_of_workers:
        raw = dict(pool_of_workers.map(run, [(x, n) for n in RUNS for x in scenes + zoo],
                                       chunksize=8))
    rows = []
    for name in RUNS:
        missed, judged = [], 0
        for label in scenes:
            scenario, variant = label.split("/")
            twin = CATALOGUE[scenario].twins.get(variant)
            passed = check(label, raw[label, name], raw[twin, name] if twin else None)["passed"]
            judged += passed is not None
            if passed is False:
                missed.append(label.removesuffix("/default"))
        z = pool(raw[label, name] for label in zoo)
        rows.append({"run": name, "passed": f"{judged - len(missed)}/{judged}",
                     **{k: round(z[k], 3) for k in ("idf1", "track_pod", "track_far")},
                     "surplus": z["fragmentation"], "weld": round(z["weld_rate"], 3),
                     "missed": " ".join(missed)})
    return pd.DataFrame(rows)


def figure(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for row, name in zip(axes, ("S04", "S01"), strict=True):
        scene = build(name)
        for ax, field in zip(row, FIELDS, strict=True):
            out = PacketTracker(dataclasses.replace(
                default_config(), amplitude_field=field)).tracks(scene.v)
            days = (scene.v.time.values - scene.v.time.values[0]) / np.timedelta64(1, "D")
            im = ax.pcolormesh(scene.v.longitude, days, out.amplitude.max("latitude"),
                               cmap="viridis", vmin=0, vmax=36, shading="nearest")
            crest = scene.truth.lineages
            ax.plot(crest.lon, (crest.time - scene.v.time.values[0]) / np.timedelta64(1, "D"),
                    "w.", ms=2)
            for n, g in out.steps.groupby("track_id"):
                ax.plot(g.lon, (g.time - scene.v.time.values[0]) / np.timedelta64(1, "D"), "o",
                        ms=6, color=plt.cm.tab10(n % 10), mec="k", mew=0.5)
            ax.set_title(f"{name}, {field}: {out.steps.track_id.nunique()} track(s)")
            ax.set_xlabel("longitude")
        row[0].set_ylabel("days")
    fig.colorbar(im, ax=axes, label="smoothed amplitude, highest over latitude (m/s)")
    fig.savefig(path, dpi=80)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_colwidth", 400)
    tables = {
        "1 steady 30 m/s wave: amplitude along the axis": pd.DataFrame(
            [steady_wave(k, h) for k in (4, 5, 7, 9) for h in (7, 10, 14)]),
        "2 tilted 30 m/s packet: peak": pd.DataFrame(
            [tilted_packet(t) for t in (0, 30, 45, 60, 75)]),
        "3 April 2011: share below |v|/2": april().to_frame().T,
        "4 benchmark, development seeds": benchmark(args.jobs),
    }
    for title, table in tables.items():
        print(f"\n== {title}\n{table.to_string(index=False)}")
        table.to_csv(args.out / f"table{title[0]}.csv", index=False)
    figure(args.out / "ripple.png")


if __name__ == "__main__":
    main()
