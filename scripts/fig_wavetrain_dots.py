"""Maps from which Joy groups peaks into wavetrains: v and large numbered dots, no track lines.

    JUDGE_MONTH=2024-10 PYTHONPATH=.:scripts python scripts/fig_wavetrain_dots.py OUTDIR

Same field, times (12 UTC on the 13th, 15th and 17th) and peaks as the frames of
``november_judgement.py movie``, whose track lines hid the dots on a phone. Shows no graph and no label.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from movie_fields_april import WIND
from november_judgement import HALVES, STATE, prepare

NAMES = ("Atlantic edge, Europe, Asia", "Pacific, North America, Atlantic")


def main(out: Path) -> None:
    prepare(str(out), str(out))
    v, marks = STATE["v"], STATE["marks"]
    wide = np.concatenate([v.longitude.values - 360, v.longitude.values, v.longitude.values + 360])
    for k in (36, 84, 132):
        now = pd.Timestamp(v.time.values[k])
        here = marks[marks.time == now]
        field = np.concatenate([v.values[k]] * 3, axis=1)
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 9.6), dpi=150)
        fig.subplots_adjust(left=0.1, right=0.97, top=0.87, bottom=0.04, hspace=0.17)
        for ax, (west, east), name in zip(axes, HALVES, NAMES, strict=True):
            use = (wide >= west - 1) & (wide <= east + 1)
            ax.pcolormesh(wide[use], v.latitude, field[:, use], cmap=WIND, vmin=-50, vmax=50,
                          shading="nearest", rasterized=True)
            for line in STATE["coast"]:
                for shift in (0, 360):
                    ax.plot(line[:, 0] + shift, line[:, 1], color="#52514e", lw=0.8, alpha=0.6)
            for m in here.itertuples():
                for x in (m.lon - 360, m.lon, m.lon + 360):
                    if west <= x <= east:
                        ax.plot(x, m.lat, "o", ms=31, color="#ffd21f", mec="black", mew=2.5,
                                zorder=5, clip_on=False)
                        ax.text(x, m.lat, str(m.track), fontsize=20, weight="bold", ha="center",
                                va="center_baseline", color="black", zorder=6)
            ticks = list(range(0, 181, 40)) if west < 0 else list(range(180, east + 1, 40))
            ax.set(xlim=(west, east), ylim=(15, 80), yticks=(30, 45, 60, 75), xticks=ticks)
            ax.set_yticklabels([f"{y}°N" for y in (30, 45, 60, 75)])
            ax.set_xticklabels([f"{x}°E" if x < 180 else "180°" if x == 180 else f"{360 - x}°W"
                                if x < 360 else f"{x - 360}°E" for x in ticks])
            ax.tick_params(labelsize=13)
            ax.set_title(name, fontsize=14, loc="left")
        fig.text(0.1, 0.95, f"{now:%d %B %Y, %H} UTC", fontsize=22, weight="bold")
        fig.text(0.1, 0.918, "Yellow dots: numbered peaks. Red: southerly, blue: northerly", fontsize=13)
        fig.savefig(out / f"dots{now:%d}.png")
        plt.close(fig)
        print(f"{now:%d %b}", sorted(here.track.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
