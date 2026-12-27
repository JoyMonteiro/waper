"""Two maps for a phone: v, the crest-trough graph and the total-band peaks, November 2024.

    PYTHONPATH=.:scripts python scripts/fig_november_graph.py OUTDIR

Edge threshold 0.02 m/s per km. Purple edges join two peaks, black ones stay inside one basin or
have an end in none. Not a test: the hours were picked after ``november_graph_links.py`` was run.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import probe_cosine_weight  # noqa: F401  (registers the trial fields for the pickle)
from cartopy.io import shapereader
from matplotlib.patheffects import withStroke
from movie_fields_april import INK, WIND
from november_judgement import load
from probe_amplitude_ripple import default_config

from waper.interface.api import _identify_rwps

PANELS = (("2024-11-13T15", 190, 400), ("2024-11-18T15", 210, 420))


def main(out: Path) -> None:
    v = load()
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins
    rows = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    coast = shapereader.Reader(shapereader.natural_earth("110m", "physical", "coastline"))
    lines = [np.asarray(p.coords) for s in coast.geometries() for p in getattr(s, "geoms", [s])]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 9.0), dpi=150)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.04, hspace=0.2)
    for ax, (time, west, east) in zip(axes, PANELS, strict=True):
        now = v.sel(time=time)
        graph = _identify_rwps(now, dataclasses.replace(
            default_config(), edge_pruning_threshold=0.02)).pruned_graph
        basin = basins.sel(time=time)

        def owner(n, graph=graph, basin=basin):
            lon, lat = graph.nodes[n]["coords"][:2]
            return int(basin.sel(longitude=lon % 360, latitude=lat, method="nearest"))

        x = np.concatenate([v.longitude.values, v.longitude.values + 360])
        ax.pcolormesh(x, v.latitude, np.concatenate([now.values] * 2, axis=1), cmap=WIND, vmin=-50,
                      vmax=50, shading="nearest", rasterized=True)
        for line in lines:
            for shift in (0, 360):
                ax.plot(line[:, 0] + shift, line[:, 1], color="#52514e", lw=0.8, alpha=0.7)
        for a, b in graph.edges:
            p, q = (graph.nodes[n]["coords"] for n in (a, b))
            x0 = p[0] % 360
            x1 = x0 + (q[0] - p[0] + 180) % 360 - 180
            between = owner(a) and owner(b) and owner(a) != owner(b)
            for shift in (0, 360, -360):
                ax.plot([x0 + shift, x1 + shift], [p[1], q[1]], "-o", ms=5, lw=4 if between else 2,
                        color="#4a3aa7" if between else INK, mec="white", mew=0.8,
                        zorder=4 if between else 3)
        for m in rows[rows.time == pd.Timestamp(time)].itertuples():
            for lon in (m.lon, m.lon + 360):
                if west + 3 < lon < east - 3:
                    ax.plot(lon, m.lat, "*", ms=22, color="#eda100", mec=INK, mew=1.2, zorder=5)
                    ax.text(lon + 4, min(m.lat + 3, 73), str(m.track), fontsize=20, weight="bold",
                            color=INK, zorder=6, clip_on=True,
                            path_effects=[withStroke(linewidth=4.5, foreground="white")])
        ticks = range(west + 10 - (west + 10) % 40, east, 40)
        ax.set(xlim=(west, east), ylim=(15, 80), yticks=(30, 45, 60, 75),
               xticks=[t for t in ticks if t >= west])
        ax.set_yticklabels([f"{y}°N" for y in (30, 45, 60, 75)])
        ax.set_xticklabels([f"{360 - t}°W" if t < 360 else f"{t - 360}°E" for t in ax.get_xticks()])
        ax.tick_params(labelsize=13)
        ax.set_title(f"{pd.Timestamp(time):%d November, %H} UTC", fontsize=17, weight="bold", loc="left")
    fig.text(0.1, 0.955, "Crest–trough graph and amplitude peaks", fontsize=19, weight="bold")
    fig.text(0.1, 0.915, "Stars: peaks. Purple: an edge that joins two peaks.\nBlack: other edges. "
             "Colours: v at 300 hPa", fontsize=13, va="center")
    fig.savefig(out / "graph.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
