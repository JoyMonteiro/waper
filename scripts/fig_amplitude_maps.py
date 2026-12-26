"""Latitude-longitude maps of the amplitude fields over v, around the track break of scene S04.

    python scripts/fig_amplitude_maps.py OUT.png

The maps behind the S04 row of ``ripple.png`` (``scripts/probe_amplitude_ripple.py``). Colours are
the input v at that instant. Contours are the amplitude the tracker uses: T21 and a 24 h running
mean. ``total_band`` is a trial that exists only in the probe script.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from probe_amplitude_ripple import PacketTracker, build, default_config

COLUMNS = {
    "Monogenic, n 4–24 (current default)": {},
    "Zonal, k 3–11": {"amplitude_field": "zimin_zonal"},
    "Total band, n 6–24 (recommended trial)": {
        "amplitude_field": "total_band", "monogenic_wavenumbers": (6, 24)},
}
DAYS = (2.5, 3.0, 3.5, 3.75, 4.25, 4.75)  # the monogenic track breaks between 3.5 and 3.75
LEVELS = np.arange(14, 33, 3)  # from the 14 m/s marker floor
WIND = LinearSegmentedColormap.from_list("wind", ["#2a78d6", "#f0efec", "#e34948"])
INK, MUTED = "#0b0b0b", "#52514e"
MARKS = (("o", "#eda100"), ("D", "#4a3aa7"))  # the track before the break, any later track


def main(path: Path) -> None:
    scene = build("S04")
    v, start = scene.v, scene.v.time.values[0]
    centre = scene.truth.packets.set_index("time").lon_c
    fig, axes = plt.subplots(len(DAYS), 3, figsize=(15, 13.5), sharex=True, sharey=True,
                             constrained_layout=True)
    for col, (title, settings) in enumerate(COLUMNS.items()):
        out = PacketTracker(dataclasses.replace(default_config(), **settings)).tracks(v)
        steps = out.steps.assign(day=(out.steps.time - start) / np.timedelta64(1, "D"))
        first = steps[steps.day == DAYS[0]].track_id.iloc[0]
        for row, day in enumerate(DAYS):
            ax, time = axes[row, col], start + np.timedelta64(round(day * 24), "h")
            wind = ax.pcolormesh(v.longitude, v.latitude, v.sel(time=time), cmap=WIND, vmin=-36,
                                 vmax=36, shading="nearest", rasterized=True)
            e = out.amplitude.sel(time=time)
            lines = ax.contour(v.longitude, v.latitude, e, LEVELS, colors=INK,
                               linewidths=np.linspace(0.6, 2.2, LEVELS.size))
            ax.clabel(lines, LEVELS[::2], fontsize=8, fmt="%d")
            ax.axvline(float(centre[time]), color=MUTED, lw=1.2, ls="--")
            for _, m in steps[(steps.day >= DAYS[0]) & (steps.day <= day)].iterrows():
                shape, colour = MARKS[int(m.track_id != first)]
                now = m.day == day
                ax.plot(m.lon, m.lat, shape, ms=11 if now else 4, color=colour, mec="white",
                        mew=1.5 if now else 0.5, zorder=6 if now else 5)
            along = e.sel(latitude=51.25)
            here = steps[steps.day == day].iloc[0]
            print(f"{title:42s} day {day:4.2f} track {here.track_id} marker {here.lon:5.1f}E "
                  f"true {float(centre[time]):5.1f}E  amplitude: marker {here.amplitude:4.1f}, "
                  f"true centre {float(along.interp(longitude=float(centre[time]))):4.1f} m/s")
            ax.set(xlim=(40, 230), ylim=(20, 80))
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.spines[:].set_color("#c3c2b7")
            if row == 0:
                ax.set_title(title, fontsize=12, color=INK, weight="bold")
            if row == len(DAYS) - 1:
                ax.set_xlabel("longitude (°E)", color=MUTED)
        for row, day in enumerate(DAYS):
            axes[row, 0].set_ylabel(f"day {day:g}\nlatitude (°N)", color=INK)
    handles = [
        Line2D([], [], marker="o", color="none", mfc=MARKS[0][1], mec="white", ms=11,
               label="marker, track present on day 2.5"),
        Line2D([], [], marker="D", color="none", mfc=MARKS[1][1], mec="white", ms=10,
               label="marker, new track after the break"),
        Line2D([], [], color=MUTED, ls="--", label="true packet centre"),
        Line2D([], [], color=INK, label="amplitude, every 3 m/s from 14 (thicker = larger)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, fontsize=10)
    fig.colorbar(wind, ax=axes, shrink=0.5, label="input v (m/s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
