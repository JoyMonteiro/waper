"""A total-band field with a zonal upper limit: total wavenumber n >= 4 and zonal wavenumber k <= 11.

    PYTHONPATH=.:scripts python scripts/probe_hybrid_band.py [--part packets|scenes|zoo|april] [--jobs N]

The lower limit in n is there to keep long and tilted packets, the upper limit in k to drop
short-wave noise. n <= 24 throughout. Trials, not part of the package. Smoothing, markers and linking
are those of ``Waper.track_packets``. Development data only (zoo seeds 0-99).

  packets : smallest value, over two phases, of the highest amplitude of a packet, unsmoothed
  scenes  : the judged scenes against their bars
  zoo     : pooled score; packets with |axis tilt| below and above 20 degrees apart, if there are any
  april   : 12-18 April 2011, share of extrema of |v| >= 20 m/s with amplitude below |v| / 2
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import probe_amplitude_ripple as ripple
from probe_amplitude_ripple import default_config, field_of

from waper.evaluation.matching import match, scored_rows
from waper.evaluation.metrics import pool, score
from waper.evaluation.packet import PacketTracker
from waper.synthetic.scenarios import CATALOGUE, build, random_scene
from waper.tracking.packets import amplitude, tracker


@dataclasses.dataclass(frozen=True)
class Hybrid:
    n_min: int = 4
    k_max: int = 11
    n_max: int = 24
    truncation: int = 42

    def compute(self, v):
        globe = amplitude._Globe.for_grid(v.latitude.values, v.longitude.values)
        sh = globe.transform(self.truncation)
        keep = (sh.l >= self.n_min) & (sh.l <= self.n_max) & (sh.m <= self.k_max)
        k = np.fft.fftfreq(v.sizes["longitude"])
        out = [np.abs(np.fft.ifft(np.fft.fft(
            globe.from_grid @ sh.synth(globe.analyse(f, self.truncation) * keep), axis=-1
        ) * (1 + np.sign(k)), axis=-1)) for f in v.values]
        return v.copy(data=np.stack(out))


FIELDS = {
    "monogenic (default)": amplitude.Monogenic(),
    "zonal, k 3-11": amplitude.ZiminZonal(),
    "total band, n >= 4": Hybrid(4, 24),
    "total band, n >= 6": Hybrid(6, 24),
    **{f"n >= 4, k <= {k}": Hybrid(4, k) for k in (9, 11, 13)},
}
_package_field = tracker.make_field


def _make_field(name, **kw):
    return FIELDS[name[6:]] if name.startswith("trial:") else _package_field(name, **kw)


tracker.make_field = _make_field  # only in this process and its workers


def packets_table() -> pd.DataFrame:
    lat = np.arange(89.5, 0, -1.0)
    y, x = np.meshgrid(lat, np.arange(360.0), indexing="ij")
    rows, inner = [], (lat > 5) & (lat < 85)

    def add(name, lat0, amp, wavelength, along_half, across_half, tilt):
        a, dx, dy = np.deg2rad(tilt), (x - 180) * np.cos(np.deg2rad(lat0)), y - lat0
        along, across = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        shape = amp * np.exp(-np.log(2) * ((along / along_half) ** 2 + (across / across_half) ** 2))
        row = {"packet": name, "true": amp}
        for f, field in FIELDS.items():
            row[f] = round(min(float(field.compute(field_of(
                shape * np.cos(2 * np.pi * along / wavelength + p), lat)).values[0, inner].max())
                for p in (0, np.pi / 2)), 1)
        rows.append(row)

    for tilt in (0, 30, 45, 60, 75, 90):
        add(f"tilted {tilt}", 45, 30, 30, 21, 8, tilt)
    for tilt in (-45, -60):
        add(f"tilted {tilt}", 45, 30, 30, 21, 8, tilt)
    for k, half in ((4, 40), (9, 25)):
        for lat0 in (35, 50, 60):
            c = np.cos(np.deg2rad(lat0))
            add(f"k {k}, {lat0}N", lat0, 35, 360 / k * c, half * c, 10, 0)
    return pd.DataFrame(rows).set_index("packet").T


def run(task):
    label, field = task
    scenario, variant = label.split("/")
    zoo = scenario == "zoo"
    scene = random_scene(int(variant)) if zoo else build(scenario, variant)
    track = PacketTracker(dataclasses.replace(default_config(), amplitude_field=f"trial:{field}"))
    if float(scene.v.latitude.max()) < 0:
        track = track.mirrored()
    try:
        out = track.run(scene.v)
        result = score(scene.truth, out)
    except ValueError as error:
        return task, {"error": str(error)}, []
    shares = []
    if zoo:
        tilt = scene.meta.get("tilts", {})
        need = scene.truth.packets[scored_rows(scene.truth)].groupby("packet_id").size()
        pairs = match(scene.truth, out).pairs
        best = pairs[pairs.scored].groupby(["packet_id", "track_id"]).size()
        share = (best.groupby("packet_id").max() / need).reindex(need.index).fillna(0.0)
        ids = pairs[pairs.scored].groupby("packet_id").track_id.nunique()
        shares = [(float(tilt.get(str(p), 0.0)), float(share[p]), int(ids.get(p, 0)))
                  for p in need.index]
    return task, result, shares


def scenes_table(jobs: int) -> pd.DataFrame:
    from benchmarks.bars import check

    scenes = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants
              if not v.startswith("0.25deg")]  # these only cost time
    with ProcessPoolExecutor(jobs) as workers:
        done = {t: s for t, s, _ in workers.map(run, [(x, f) for f in FIELDS for x in scenes],
                                                chunksize=4)}
    rows = []
    for f in FIELDS:
        missed, judged = [], 0
        for x in scenes:
            scenario, variant = x.split("/")
            twin = CATALOGUE[scenario].twins.get(variant)
            passed = check(x, done[x, f], done[twin, f] if twin else None)["passed"]
            judged += passed is not None
            if passed is False:
                missed.append(x.removesuffix("/default").replace("depth_", "").replace("seed_", ""))
        rows.append({"field": f, "passed": f"{judged - len(missed)}/{judged}",
                     "missed": " ".join(missed)})
    return pd.DataFrame(rows).set_index("field")


def zoo_table(jobs: int) -> pd.DataFrame:
    with ProcessPoolExecutor(jobs) as workers:
        done = list(workers.map(run, [(f"zoo/{s}", f) for f in FIELDS for s in range(100)],
                                chunksize=5))
    rows = []
    for f in FIELDS:
        mine = [(s, shares) for (_, field), s, shares in done if field == f]
        z = pool(s for s, _ in mine)
        packets = np.array([p for _, shares in mine for p in shares])
        row = {"field": f, "idf1": z["idf1"], "pod": z["track_pod"], "far": z["track_far"],
               "false": z["_false_tracks"], "surplus": z["fragmentation"],
               "missed": z["n_missed"], "weld": z["weld_rate"]}
        for name, some in (("|tilt|<20", np.abs(packets[:, 0]) < 20),
                           ("poleward", packets[:, 0] >= 20),
                           ("equatorward", packets[:, 0] <= -20)):
            if some.any():
                row[f"pod {name} ({some.sum()})"] = (packets[some, 1] >= 0.5).mean()
                row[f"tracks {name}"] = packets[some, 2].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("field").round(3)


def april_table() -> pd.DataFrame:
    ripple.FIELDS = FIELDS
    return ripple.april().to_frame("April 2011").T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    parser.add_argument("--part", choices=("packets", "scenes", "zoo", "april"), action="append")
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 200)
    parts = {"packets": packets_table, "scenes": lambda: scenes_table(args.jobs),
             "zoo": lambda: zoo_table(args.jobs), "april": april_table}
    for name in args.part or parts:
        print(f"\n== {name}\n{parts[name]().to_string()}", flush=True)


if __name__ == "__main__":
    main()
