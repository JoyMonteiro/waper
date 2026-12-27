"""Post hoc check of ``energy_speed.py``: phase and group speed of ERA5 v from its frequencies, and a figure.

    PYTHONPATH=.:scripts python scripts/energy_speed_waves.py waves|months|figure OUTDIR

``waves``: the phase that zonal wavenumber k gains in 12 h gives its frequency w(k); w / k is the speed of ridges
and troughs, and w(k + 1) - w(k) the speed of the energy of waves around k + 1/2 (35-60N, April-November 2024,
monthly mean removed). It uses no correlation in longitude, no envelope and no track.
``months``: the place of the tracks between ridges (0) and energy (1), with whole months resampled.
``figure``: the energy around the tracked peaks.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from energy_speed import HOURS, NAMES, NORTH, REPO, SHIFT, SOUTH, middle, place, speeds

from waper.io.fields import load_v

MONTHS = [f"2024{m:02d}" for m in range(4, 12)]


def turning(name: str) -> tuple:
    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{name}.nc", start=f"{name[:4]}-{name[4:]}-01T00",
               coarsen=None).isel(time=slice(None, None, 6)).load()
    lat = v.latitude.values
    band = (lat >= SOUTH) & (lat <= NORTH)
    f = np.fft.rfft((v - v.mean("time")).values[:, band].astype(float), axis=-1)[..., :17]
    return lat[band], (np.conj(f[:-2]) * f[2:]).sum(0), (np.abs(f) ** 2).sum(0)


def waves() -> None:
    with ProcessPoolExecutor(4) as workers:
        lat, later, power = zip(*workers.map(turning, MONTHS), strict=True)
    cos, rng = np.cos(np.deg2rad(lat[0])), np.random.default_rng(0)
    metres, k = 6.371e6 * cos[:, None], np.arange(17)

    def result(pick):
        w = -np.angle(sum(later[i] for i in pick)) / (12 * 3600)
        p = sum(power[i] for i in pick) * cos[:, None]
        phase = np.average(w[:, 1:] / k[1:] * metres, axis=0, weights=p[:, 1:])
        pair = np.minimum(p[:, 1:], p[:, :-1])
        group = np.average(np.diff(w, axis=1) * metres, axis=0, weights=pair)
        use = slice(4, 15)
        return phase, group, np.average(group[use], weights=pair.sum(0)[use]), p.sum(0) / p[:, 1:].sum()

    phase, group, mean, share = result(range(8))
    boot = [result(rng.integers(0, 8, 8))[2] for _ in range(2000)]
    print("k    share  ridges and troughs   energy (between k and k + 1), m/s")
    for i in range(3, 13):
        print(f"{i:2d}   {share[i]:.2f}   {phase[i - 1]:5.1f}   {group[i]:5.1f}")
    print(f"energy speed, k 4-15: {mean:.1f} m/s ({np.percentile(boot, 2.5):.1f} to {np.percentile(boot, 97.5):.1f}, months resampled)")


def months(out: Path) -> None:
    data = {n: [pd.read_pickle(out / f"real_{m}_{n}_3.pkl") for m in MONTHS] for n in NAMES}
    rng, rows = np.random.default_rng(0), []
    for draw in [np.arange(8), *rng.integers(0, 8, (1000, 8))]:
        s = speeds([data["total"][i] for i in draw])
        row = {"energy": s["envelope of v, 48 h"], "ridges": s["ridges and troughs"]}
        for n in NAMES:
            m = pd.concat([data[n][i]["moves"].query("lag == 48") for i in draw])
            row[n] = middle(m)[1]
            row[f"place {n}"] = place(row[n], s)
        rows.append(row)
    t = pd.DataFrame(rows)
    for a, b in (("total", "monogenic"), ("zonal", "total"), ("zonal", "monogenic"), ("energy", "total"), ("energy", "zonal")):
        t[f"{a} - {b}"] = t[a] - t[b]
    print(pd.DataFrame({"value": t.iloc[0], "low": t.iloc[1:].quantile(0.025), "high": t.iloc[1:].quantile(0.975)})
          .round(2).to_string())


def figure(out: Path) -> None:
    parts = [pd.read_pickle(out / f"real_{m}_total_3.pkl") for m in MONTHS]
    field = sum(p["around"][0] for p in parts) / sum(p["around"][1] for p in parts)[:, None]
    s = speeds(parts)
    track = middle(pd.concat([p["moves"].query("lag == 48") for p in parts]))[1]
    fig, ax = plt.subplots(figsize=(7.2, 8.2), dpi=150)
    fig.subplots_adjust(left=0.15, right=0.96, top=0.83, bottom=0.2)
    top = np.abs(field).max()
    shade = ax.contourf(SHIFT / 1000, HOURS, field / top, levels=np.linspace(-1, 1, 21), cmap="RdBu_r")
    ax.plot(SHIFT[field.argmax(1)] / 1000, HOURS, "o", ms=7, color="black", label="most energy")
    for speed, colour, style, name in ((s["ridges and troughs"], "#1b7f5c", ":", "ridges and troughs"),
                                       (track, "black", "-", "our tracks"),
                                       (s["envelope of v, 48 h"], "#8a3ffc", "--", "energy")):
        ax.plot(speed * 3.6 * HOURS / 1000, HOURS, color=colour, ls=style, lw=2.6, label=f"{name}, {speed:.0f} m/s")
    ax.set(xlim=(-4, 8), ylim=(-72, 72), yticks=range(-72, 73, 24), xlabel="Distance east of the peak (1000 km)",
           ylabel="Hours after the peak")
    ax.xaxis.label.set_size(15)
    ax.yaxis.label.set_size(15)
    ax.tick_params(labelsize=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=13, frameon=False)
    bar = fig.colorbar(shade, ax=ax, ticks=(-1, 0, 1), pad=0.02, fraction=0.04)
    bar.ax.set_yticklabels(["-1", "0", "1"], fontsize=12)
    fig.text(0.03, 0.945, "Wave energy around our tracked peaks", fontsize=18, weight="bold")
    fig.text(0.03, 0.872, "Average over all peaks, April–November 2024, 35–60°N.\nRed: more energy than the monthly mean", fontsize=13)
    fig.savefig(out / "around.png")
    print("place of most energy (km):", dict(zip(HOURS.tolist(), SHIFT[field.argmax(1)].tolist(), strict=True)))
    print("energy at the peak's hour, every 1000 km:", (field[6] / top)[::5].round(2).tolist())


if __name__ == "__main__":
    what, folder = sys.argv[1], Path(sys.argv[2])
    waves() if what == "waves" else {"months": months, "figure": figure}[what](folder)
