"""Every graph edge that joins two numbered peaks, with its geometry, hour by hour.

    PYTHONPATH=.:scripts python scripts/wavetrain_edges.py OUTDIR

Reads the output of ``november_judgement.py track`` and writes ``edges.csv``. Edge threshold 0.02 m/s per km,
node threshold 20 m/s, every 3 h, as in ``november_graph_links.py``.
  km     : length of the edge.
  dlat, dlon : degrees between its ends; ``dlon`` is positive.
  zeros  : sign changes of v along the great circle between its ends, v averaged over +-2 cells. One
           for a trough next to a ridge; three or more if a crest and a trough were jumped over.
  weight : m/s per km, as the graph has it.
"""

from __future__ import annotations

import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from compare_fields_april import km
from november_judgement import load
from probe_amplitude_ripple import default_config
from scipy.ndimage import map_coordinates, uniform_filter

from waper.interface.api import _identify_rwps


def along(field, lat, lon, a, b, points=60) -> np.ndarray:
    """``field`` at points on the great circle from ``a`` to ``b`` (lon, lat)."""
    def xyz(p):
        x, y = np.deg2rad(p)
        return np.array([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)])
    f = np.linspace(0, 1, points)[:, None]
    p = (1 - f) * xyz(a) + f * xyz(b)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    y = np.rad2deg(np.arcsin(p[:, 2]))
    x = np.rad2deg(np.arctan2(p[:, 1], p[:, 0])) % 360
    row = np.clip((lat[0] - y) / (lat[0] - lat[1]), 0, lat.size - 1)
    return map_coordinates(field, [row, (x - lon[0]) / (lon[1] - lon[0])], order=1, mode="grid-wrap")


def edges_at(job) -> list[dict]:
    k, v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(x, y): n for n, x, y in here}
    graph = _identify_rwps(v, dataclasses.replace(
        default_config(), edge_pruning_threshold=0.02)).pruned_graph
    smooth = uniform_filter(v.values, 5, mode=("nearest", "wrap"))
    out = []
    for a, b, d in graph.edges(data=True):
        p, q = (tuple(graph.nodes[n]["coords"][:2]) for n in (a, b))
        i, j = (number.get(owner(*c), 0) for c in (p, q))
        if not i or not j or i == j:
            continue
        if i > j:
            i, j, p, q = j, i, q, p
        s = np.sign(along(smooth, lat, lon, p, q))
        out.append({"time": v.time.values, "k": k, "a": i, "b": j, "lon_a": p[0], "lat_a": p[1], "lon_b": q[0],
                    "lat_b": q[1], "km": float(km(*p, *q)), "dlat": abs(p[1] - q[1]),
                    "dlon": abs((p[0] - q[0] + 180) % 360 - 180), "zeros": int((np.diff(s) != 0).sum()),
                    "weight": d["weight"]})
    return out


def main(out: Path) -> None:
    v = load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    jobs = []
    for k in range(0, v.sizes["time"], 3):
        here = rows[rows.time == pd.Timestamp(v.time.values[k])]
        jobs.append((k, v.isel(time=k), basins[k], list(zip(here.track, here.lon, here.lat, strict=True))))
    with ProcessPoolExecutor(5) as workers:
        table = pd.DataFrame([r for part in workers.map(edges_at, jobs, chunksize=3) for r in part])
    table.to_csv(out / "edges.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
