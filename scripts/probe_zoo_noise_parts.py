"""The recalibrated zoo: which part of the noise makes tracking harder, and for which field.

    PYTHONPATH=.:scripts python scripts/probe_zoo_noise_parts.py [--jobs N]

Zoo seeds 0-99; everything but the amplitude field as in ``Waper.track_packets``. Asked after the
scores of the new zoo were seen.

  1  total-band field (n 4-24, a trial), old or new spectrum with old or new memory. The noise
     variance is the same in all four.
  2  the new zoo with other amplitude fields.
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import probe_band_low_end as band

from waper.synthetic import scenarios

OLD_SPECTRUM = tuple(np.minimum(1.0, (np.arange(1, 16) / 5.0) ** -2.0) ** 2)
SPECTRA = {"old": OLD_SPECTRUM, "ERA5": scenarios.ZOO_NOISE_SPECTRUM}
MEMORIES = {"36 h": 36.0, "ERA5": scenarios.ZOO_NOISE_MEMORY_HOURS}
FIELDS = {"monogenic, n 4-24 (default)": {}, "zonal, k 3-11": {"amplitude_field": "zimin_zonal"},
          **{f"total band, n {a}-{b}": {"amplitude_field": f"band:{a}:0:{b}"}
             for a, b in ((4, 24), (6, 24), (4, 18), (4, 15), (4, 12))}}


def run(task):
    spectrum, memory, field, seed = task
    scenarios.ZOO_NOISE_SPECTRUM = SPECTRA[spectrum]
    scenarios.ZOO_NOISE_MEMORY_HOURS = MEMORIES[memory]
    scene = scenarios.random_scene(seed)
    config = dataclasses.replace(band.default_config(), **FIELDS[field])
    return task, band.score(scene.truth, band.PacketTracker(config).run(scene.v))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4)
    jobs = parser.parse_args().jobs
    parts = [(s, m, "total band, n 4-24") for s in SPECTRA for m in MEMORIES]
    fields = [("ERA5", "ERA5", f) for f in FIELDS]
    runs = list(dict.fromkeys(parts + fields))
    with ProcessPoolExecutor(jobs) as workers:
        done = list(workers.map(run, [(*r, i) for r in runs for i in range(100)], chunksize=5))
    for title, wanted in (("1", parts), ("2", fields)):
        rows = []
        for r in wanted:
            z = band.pool(score for task, score in done if task[:3] == r)
            rows.append({"spectrum": r[0], "memory": r[1], "field": r[2], "idf1": z["idf1"],
                         "pod": z["track_pod"], "far": z["track_far"], "false": z["_false_tracks"],
                         "surplus": z["fragmentation"], "missed": z["n_missed"],
                         "weld": z["weld_rate"]})
        print(f"\n== {title}\n" + pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
