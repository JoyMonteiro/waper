"""Tier B backgrounds: fields that are not packets, to hide packets in.

A phase-randomised surrogate still contains packets of a kind. Narrow-band noise with random
phases has an envelope, and that envelope beats. So a surrogate is a realistic background to
inject known packets into, and a null for comparing duration distributions; it is **not** a
zero-false-alarm test. Use ``red_noise`` for that.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .packets import EARTH_RADIUS_M, half_max_gaussian, wrap180


def red_noise(
    hours: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rms: float = 5.0,
    spectrum: Sequence[float] | None = None,
    memory_hours: float | Sequence[float] = 36.0,
    corner_wavenumber: float = 5.0,
    spectral_slope: float = 2.0,
    max_wavenumber: int = 15,
    lat_scale: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """Gaussian noise, flat up to a corner wavenumber and red beyond it, with AR(1) memory.

    The corner is there because ``v`` is a zonal derivative: its spectrum does not keep rising
    towards wavenumber 1 as that of geopotential does.

    Every harmonic is built from Fourier modes in longitude and latitude, so the same seed
    gives the same field on any grid (for the same times).

    Args:
        hours: Sampling times.
        lat: Latitudes.
        lon: Longitudes.
        rms: Root-mean-square value (m/s), of the ensemble.
        spectrum: Relative variance of zonal wavenumbers 1, 2, 3, ...; replaces the corner, the slope
            and the highest wavenumber.
        memory_hours: e-folding time of the lag correlation, for all wavenumbers or for each one.
        corner_wavenumber: s_c; wavenumber s has amplitude min(1, (s/s_c)^(−slope)).
        spectral_slope: Amplitude falls as s^(−slope) beyond the corner.
        max_wavenumber: Highest zonal wavenumber.
        lat_scale: Meridional correlation length, in degrees.
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    s = np.arange(1, (max_wavenumber if spectrum is None else len(spectrum)) + 1)
    m = np.arange(-20, 21)  # meridional modes, m cycles per 360 degrees of latitude
    zonal = (np.minimum(1.0, (s / corner_wavenumber) ** -spectral_slope) if spectrum is None
             else np.sqrt(np.asarray(spectrum, dtype=float)))
    memory = np.atleast_1d(np.asarray(memory_hours, dtype=float))
    if memory.size not in (1, s.size):
        raise ValueError(f"{memory.size} memory times for {s.size} wavenumbers")
    meridional = np.exp(-0.5 * (np.deg2rad(m * lat_scale)) ** 2)
    weight = zonal[:, None] * meridional[None, :]
    weight *= rms / np.sqrt((weight**2).sum())  # Re of a unit complex normal has variance 1/2 x 2

    def draw():
        return rng.normal(size=weight.shape) + 1j * rng.normal(size=weight.shape)

    along_lat = np.exp(1j * np.outer(m, np.deg2rad(lat)))
    along_lon = np.exp(1j * np.outer(s, np.deg2rad(lon)))
    out = np.empty((len(hours), len(lat), len(lon)), dtype=np.float32)
    state = draw()
    for i in range(len(hours)):
        if i:
            rho = np.exp(-(hours[i] - hours[i - 1]) / memory)[:, None]
            state = rho * state + np.sqrt(1.0 - rho**2) * draw()
        out[i] = np.einsum("sm,mj,si->ji", state * weight, along_lat, along_lon, optimize=True).real
    return out


def planetary_waves(
    hours: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    amplitudes: Sequence[float] = (8.0, 6.0, 5.0),
    phases: Sequence[float] = (0.0, 70.0, 200.0),
    lat0: float = 55.0,
    lat_half: float = 18.0,
) -> np.ndarray:
    """Stationary waves of wavenumber 1, 2, 3, ... with the given amplitudes (m/s)."""
    wave = sum(
        a * np.cos(np.deg2rad((n + 1) * lon - p))
        for n, (a, p) in enumerate(zip(amplitudes, phases, strict=True))
    )
    one = half_max_gaussian((lat - lat0) / lat_half)[:, None] * np.asarray(wave)[None, :]
    return np.broadcast_to(one, (len(hours), *one.shape)).astype(np.float32)


def vortex(
    hours: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    lon0: float = 180.0,
    lat0: float = 45.0,
    amplitude: float = 30.0,
    radius_km: float = 600.0,
) -> np.ndarray:
    """``v`` of an isolated stationary cyclonic vortex: a trough-ridge pair and no wave train."""
    km = np.deg2rad(1.0) * EARTH_RADIUS_M / 1000.0
    x = wrap180(lon - lon0)[None, :] * km * np.cos(np.deg2rad(lat0)) / radius_km
    y = (lat - lat0)[:, None] * km / radius_km
    one = amplitude * x * np.exp(0.5 * (1.0 - x**2 - y**2))
    return np.broadcast_to(one, (len(hours), *one.shape)).astype(np.float32)


def phase_randomised(v: np.ndarray, seed: int = 0) -> np.ndarray:
    """Surrogate of ``v`` (time, latitude, longitude) with its Fourier phases scrambled.

    Keeps the longitude-time power spectrum of every latitude, hence the wavenumbers, phase
    speeds and variance of the data. The same random phase is added at every latitude, so the
    relation between latitudes is kept too. Destroyed is the phase relation between harmonics,
    which is what makes a packet a packet.
    """
    v = np.asarray(v, dtype=float)
    # the phases of a real white-noise field have exactly the symmetry a real output needs
    noise = np.random.default_rng(seed).normal(size=(v.shape[0], v.shape[2]))
    shift = np.exp(1j * np.angle(np.fft.fft2(noise)))
    # self-conjugate terms (the mean among them) carry a sign, not a phase: leave them alone
    shift[np.abs(shift.imag) < 1e-12] = 1.0
    spectrum = np.fft.fft2(v, axes=(0, 2)) * shift[:, None, :]
    return np.fft.ifft2(spectrum, axes=(0, 2)).real
