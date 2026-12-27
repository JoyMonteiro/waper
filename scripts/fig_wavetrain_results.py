"""Maps of Joy's wavetrains against the links of WAPER's graph at 0.030 m/s per km.

    JUDGE_MONTH=2024-09 PYTHONPATH=.:scripts python scripts/fig_wavetrain_results.py OUTDIR GROUPS

GROUPS as in ``wavetrain_rule.py``. Dot colour is Joy's wavetrain (white: alone). A line joins the ridge
point of one packet to the trough point of another when WAPER's edge between them reaches 0.030; only the
strongest link of a pair is drawn. Black: both packets are in one of Joy's wavetrains. Red dashes: they are not.
Thin dots tie each point to its packet. Only direct links are drawn, not the pairs they join through a third.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from fig_wavetrain_dots import NAMES
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from movie_fields_april import WIND
from november_judgement import HALVES, STATE, prepare
from split_then_merge import graphs, ingredients
from wavetrain_rule import HOURS, read

THRESHOLD = 0.030
FILLS = ("#ffd21f", "#b79cff", "#4fd6c0")


def links(job):
    """Strongest link per pair of packets: {(a, b): (weight, point in a, point in b)}, points as lon, lat, v."""
    v, basins, here = job
    lat, lon = v.latitude.values, v.longitude.values

    def owner(x, y):
        return int(basins[np.abs(lat - y).argmin(), np.abs((lon - x + 180) % 360 - 180).argmin()])

    number = {owner(x, y): n for n, x, y in here}
    _, graph = graphs(ingredients(v), "chain", 3000)
    points = {n: (float(d["coords"][0]) % 360, float(d["coords"][1]), float(d["scalar"]))
              for n, d in graph.nodes(data=True)}
    best = {}
    for p, q, w in graph.edges(data="weight"):
        a, b = (number.get(owner(*points[n][:2])) for n in (p, q))
        if w < THRESHOLD or not a or not b or a == b:
            continue
        if a > b:
            a, b, p, q = b, a, q, p
        if (a, b) not in best or w > best[a, b][0]:
            best[a, b] = (float(w), points[p], points[q])
    return best


def near(x: float, reference: float) -> float:
    return reference + (x - reference + 180) % 360 - 180


def text(sets) -> str:
    return ", ".join("-".join(map(str, sorted(s))) for s in sorted(sets, key=lambda s: (-len(s), min(s))))


def main(out: Path, groups: str) -> None:
    prepare(str(out), str(out))
    joy, v, marks = read(groups), STATE["v"], STATE["marks"]
    basins = pd.read_pickle(out / "tracks.pkl")["total"].basins.values
    peaks = [marks[marks.time == pd.Timestamp(v.time.values[k])] for k in HOURS]
    with ProcessPoolExecutor(3) as workers:
        found = list(workers.map(links, [(v.isel(time=k).copy(), basins[k], list(zip(h.track, h.lon, h.lat, strict=True)))
                                         for k, h in zip(HOURS, peaks, strict=True)]))
    wide = np.concatenate([v.longitude.values - 360, v.longitude.values, v.longitude.values + 360])
    for k, here, (known, _), best in zip(HOURS, peaks, joy, found, strict=True):
        now = pd.Timestamp(v.time.values[k])
        at = {int(m.track): (m.lon % 360, m.lat) for m in here.itertuples()}
        trains = sorted((s for s in known if len(s) > 1), key=min)
        fill = {n: FILLS[i] for i, s in enumerate(trains) for n in s}
        g = nx.Graph(list(best))
        g.add_nodes_from(at)
        field = np.concatenate([v.values[k]] * 3, axis=1)
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 10.6), dpi=150)
        fig.subplots_adjust(left=0.1, right=0.97, top=0.83, bottom=0.035, hspace=0.15)
        for ax, (west, east), name in zip(axes, HALVES, NAMES, strict=True):
            use = (wide >= west - 1) & (wide <= east + 1)
            ax.pcolormesh(wide[use], v.latitude, field[:, use], cmap=WIND, vmin=-50, vmax=50,
                          shading="nearest", rasterized=True)
            for line in STATE["coast"]:
                for shift in (0, 360):
                    ax.plot(line[:, 0] + shift, line[:, 1], color="#52514e", lw=0.8, alpha=0.5)
            for shift in (-360, 0, 360):
                for (a, b), (_, p, q) in best.items():
                    right = any({a, b} <= s for s in known)
                    x0 = p[0] + shift
                    x1 = near(q[0], x0)
                    ax.plot([x0, x1], [p[1], q[1]], color="black" if right else "#d00000", lw=5,
                            ls="-" if right else (0, (1.6, 1)), zorder=4,
                            path_effects=[withStroke(linewidth=8, foreground="white")])
                    for n, x, (_, y, value) in ((a, x0, p), (b, x1, q)):
                        ax.plot([x, near(at[n][0], x)], [y, at[n][1]], color="black", lw=2, ls=":", zorder=4)
                        ax.plot(x, y, "^" if value > 0 else "v", ms=13, color="#c62828" if value > 0 else "#1c5cab",
                                mec="white", mew=1.8, zorder=5)
                for n, (x, y) in at.items():
                    if west <= x + shift <= east:
                        ax.plot(x + shift, y, "o", ms=27, color=fill.get(n, "white"), mec="black", mew=2.5,
                                zorder=6, clip_on=False)
                        ax.text(x + shift, y, str(n), fontsize=17, weight="bold", ha="center",
                                va="center_baseline", zorder=7)
            ticks = list(range(0, 181, 40)) if west < 0 else list(range(180, east + 1, 40))
            ax.set(xlim=(west, east), ylim=(15, 80), yticks=(30, 45, 60, 75), xticks=ticks)
            ax.set_yticklabels([f"{y}°N" for y in (30, 45, 60, 75)])
            ax.set_xticklabels([f"{x}°E" if x < 180 else "180°" if x == 180 else f"{360 - x}°W"
                                if x < 360 else f"{x - 360}°E" for x in ticks])
            ax.tick_params(labelsize=13)
            ax.set_title(name, fontsize=14, loc="left")
        fig.text(0.03, 0.962, f"{now:%d %B %Y, %H} UTC", fontsize=22, weight="bold")
        fig.text(0.03, 0.933, f"You:   {text(known)}", fontsize=15)
        fig.text(0.03, 0.908, f"Rule:  {text(nx.connected_components(g))}", fontsize=15)
        fig.legend(handles=[
            Line2D([], [], color="black", lw=5, label="link you agree with"),
            Line2D([], [], color="#d00000", lw=5, ls=(0, (1.6, 1)), label="link you don't"),
            Line2D([], [], marker="o", color="none", mfc=FILLS[0], mec="black", ms=14, label="dot colour: your train"),
        ], loc="upper left", bbox_to_anchor=(0.015, 0.9), ncol=3, frameon=False, fontsize=12.5,
            handletextpad=0.5, columnspacing=1.2)
        fig.savefig(out / f"result{now:%d}.png")
        plt.close(fig)
        print(f"{now:%d %b}  Joy {text(known)} | rule {text(nx.connected_components(g))} | links "
              + ", ".join(f"{a}-{b} {w:.3f}" for (a, b), (w, *_) in sorted(best.items())))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
