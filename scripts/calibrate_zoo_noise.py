"""Measure what the background noise of the zoo should look like. No tracker is run.

    PYTHONPATH=. python scripts/calibrate_zoo_noise.py

ERA5 v at 300 hPa, April-December 2024 (development data), 6-hourly, 20-80N, zonal waves 1-15:
  share   : of the variance (area-weighted) in each zonal wave
  rho(L)  : |<c(t+L) c*(t)>| / <|c|^2> of the zonal Fourier coefficient c of each latitude. The
            modulus takes out steady propagation, which the noise does not have.
The same for the zoo's packets without noise (seeds 0-99), for the share only.

Noise spectrum: what is left of the ERA5 *shares* once the packets are taken out, at the noise
variance the zoo already has (rms uniform in 3-6 m/s, so 21 m2/s2 on average):
    N_k proportional to max(0, (P + 21) R_k - P_k)
with R_k the ERA5 share, P_k the variance of the packets and P their sum.
Noise memory: the lag at which rho falls to 1/e. ``exp(-L / memory)`` is printed beside rho to show
how far one memory per wave describes it. rho does not go to zero: a modulus of a noisy estimate is
positive, at about 0.05-0.1 for this record.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from waper.io.fields import load_v
from waper.synthetic.scenarios import random_packets
from waper.synthetic.scene import Grid, compose

ERA5 = Path(__file__).resolve().parents[1] / "datasets/era5_300hPa/1deg_hourly"
WAVES = np.arange(1, 16)
MONTHS = range(4, 13)  # 2025 onwards is sealed
NOISE_VARIANCE = (6.0**3 - 3.0**3) / 3.0 / (6.0 - 3.0)
LAGS = np.arange(0, 41)  # of 6 h


def coefficients(v) -> tuple[np.ndarray, np.ndarray]:
    """Zonal waves 1-15 at 20-80N (time, latitude, wave), and the area weights."""
    rows = (v.latitude.values >= 20) & (v.latitude.values <= 80)
    c = np.fft.rfft(v.values[:, rows], axis=-1)[..., WAVES] / v.sizes["longitude"]
    weight = np.cos(np.deg2rad(v.latitude.values[rows]))
    return c * np.sqrt(2.0), weight / weight.sum()


def load_month(month: int):
    v = load_v(ERA5 / f"v300_2024{month:02d}.nc", coarsen=None)
    return coefficients(v.isel(time=slice(0, None, 6)))


def packets_only(seed: int) -> np.ndarray:
    packets, events = random_packets(seed)
    c, w = coefficients(compose("", packets, Grid(15.0, 2.5, 6.0), events=events).v)
    return np.einsum("tyk,y->k", np.abs(c) ** 2, w) / len(c)


def main() -> None:
    with ThreadPoolExecutor(3) as pool:
        months = list(pool.map(load_month, MONTHS))
    weight = months[0][1]
    monthly = np.array([np.einsum("tyk,y->k", np.abs(c) ** 2, weight) / len(c) for c, _ in months])
    c = np.concatenate([m[0] for m in months])
    variance = np.einsum("tyk,y->k", np.abs(c) ** 2, weight) / len(c)
    packets = np.mean([packets_only(s) for s in range(100)], axis=0)

    real = variance / variance.sum()
    left = (packets.sum() + NOISE_VARIANCE) * real - packets
    noise = np.maximum(left, 0) / np.maximum(left, 0).sum()
    old = np.minimum(1.0, (WAVES / 5.0) ** -2.0) ** 2
    rho = np.array([np.abs(np.einsum("tyk,tyk->yk", c[lag:], c[:len(c) - lag].conj()))
                    for lag in LAGS])  # modulus at each latitude, then the area mean
    rho = np.einsum("lyk,y->lk", rho / (len(c) - LAGS)[:, None, None], weight)
    rho /= rho[0]
    table = pd.DataFrame({
        "k": WAVES, "era5": real, "month min": (monthly / monthly.sum(1, keepdims=True)).min(0),
        "month max": (monthly / monthly.sum(1, keepdims=True)).max(0),
        "packets": packets / packets.sum(), "left (m2/s2)": left, "noise": noise,
        "old noise": old / old.sum()})
    memory = np.array([np.interp(-np.exp(-1), -rho[:first + 1, i], LAGS[:first + 1] * 6.0)
                       for i, first in enumerate((rho < np.exp(-1)).argmax(0))])
    table["memory (h)"] = memory
    for days in (1, 2, 5, 10):
        table[f"rho {days}d"] = [f"{r:.2f} ({np.exp(-24 * days / m):.2f})"
                                 for r, m in zip(rho[4 * days], memory, strict=True)]
    pd.set_option("display.width", 250)
    print(table.round({"memory (h)": 0}).round(3).to_string(index=False))
    print(f"\nvariance of waves 1-15 (m2/s2): ERA5 {variance.sum():.0f} "
          f"(months {monthly.sum(1).min():.0f}-{monthly.sum(1).max():.0f}), "
          f"zoo packets {packets.sum():.1f}, zoo noise {NOISE_VARIANCE:.0f}")
    for name, x in (("ERA5", real), ("packets", packets / packets.sum()), ("noise", noise),
                    ("old noise", old / old.sum()),
                    ("zoo now", (packets + 21 * old / old.sum()) / (packets.sum() + 21)),
                    ("zoo new", (packets + 21 * noise) / (packets.sum() + 21))):
        print(f"share of waves 1-3, {name}: {x[:3].sum():.3f}")
    print("\nZOO_NOISE_SPECTRUM =", tuple(float(x) for x in noise.round(3)))
    print("ZOO_NOISE_MEMORY_HOURS =", tuple(float(x) for x in memory.round()))


if __name__ == "__main__":
    main()
