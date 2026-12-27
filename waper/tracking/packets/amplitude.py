"""Amplitude fields E(λ, φ, t) whose maxima mark wave packets (plan §4.2, C1).

An amplitude field turns the oscillating wind ``v`` into the slowly varying strength of the wave
train that carries it, in the units of ``v``. It places markers and labels graph nodes; it never
defines the extent of a packet.

:class:`Monogenic` is the default. :class:`ZiminZonal` is the envelope of the literature, kept for
comparison. :func:`smooth` is applied to either.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
import xarray as xr
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

KM_PER_DEG = 111.195
DIMS = ("time", "latitude", "longitude")
#: Rows of the grid the spherical harmonic transforms use, at least: 1°.
_MIN_ROWS = 181


class AmplitudeField(Protocol):
    """Anything that turns ``v`` into an amplitude of the same shape and units."""

    def compute(self, v: xr.DataArray) -> xr.DataArray:
        """Amplitude of ``v`` (time, latitude, longitude)."""
        ...


# --- the sphere --------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _transform(truncation: int, n_lat: int, n_lon: int) -> Any:
    """An SHTns transform on a regular grid with poles, north first."""
    try:
        import shtns
    except ImportError as error:
        raise ImportError(
            "spherical harmonics need SHTns (pip install 'waper[packets]', with FFTW present). "
            "Without it use amplitude_field='zimin_zonal' and spatial_smoothing='gaussian'."
        ) from error

    order = min(truncation, (n_lon - 1) // 2)
    sh = shtns.sht(truncation, order)
    sh.set_grid(n_lat, n_lon, shtns.sht_reg_poles | shtns.SHT_PHI_CONTIGUOUS, 1e-10)
    return sh


@dataclass(frozen=True)
class _Globe:
    """Carries rows of a field to the transform's grid and back.

    A field of one hemisphere is reflected evenly across the equator. Rows are interpolated with a
    cubic spline; longitudes are used as they are, since a transform does not care where 0° is.
    """

    to_grid: np.ndarray  # (grid rows, input rows)
    from_grid: np.ndarray  # (input rows, grid rows)
    n_lon: int

    @classmethod
    def for_grid(cls, lat: np.ndarray, lon: np.ndarray) -> _Globe:
        return _globe(tuple(np.asarray(lat, float)), tuple(np.asarray(lon, float)))

    def transform(self, truncation: int) -> Any:
        return _transform(truncation, self.to_grid.shape[0], self.n_lon)

    def analyse(self, field: np.ndarray, truncation: int) -> np.ndarray:
        grid = np.ascontiguousarray(self.to_grid @ field, dtype=float)
        return self.transform(truncation).analys(grid)


@lru_cache(maxsize=8)
def _globe(lat_key: tuple[float, ...], lon_key: tuple[float, ...]) -> _Globe:
    lat, lon = np.array(lat_key), np.array(lon_key)
    spacing = np.diff(lon)
    if not np.allclose(spacing, spacing[0], atol=1e-3) or not np.isclose(
        abs(spacing[0]) * lon.size, 360.0, atol=0.1
    ):
        raise ValueError("spherical harmonics need evenly spaced longitudes around the globe")
    if lon.size < 2 * 21 + 1:
        raise ValueError(f"{lon.size} longitudes are too few for a T21 transform")
    step = float(np.abs(np.diff(np.sort(lat))).max())
    rows = np.eye(lat.size)
    if lat.min() < -1e-6 and lat.max() > 1e-6:
        reach_ok = lat.max() >= 90 - 1.5 * step and lat.min() <= -90 + 1.5 * step
    else:
        reach_ok = np.abs(lat).max() >= 90 - 1.5 * step and np.abs(lat).min() <= 1.5 * step
        off_equator = np.abs(lat) > 1e-6
        lat, rows = (np.concatenate([lat, -lat[off_equator]]),
                     np.concatenate([rows, rows[off_equator]]))
    if not reach_ok:
        raise ValueError("spherical harmonics need a field from the equator to the pole; this one "
                         f"covers {min(lat_key):g} to {max(lat_key):g}")
    order = np.argsort(lat)
    lat, rows = lat[order], rows[order]
    grid_lat = np.linspace(90.0, -90.0, max(_MIN_ROWS, 2 * round(90.0 / step) + 1))
    # beyond the outermost rows the field is held constant
    to_grid = make_interp_spline(lat, rows, k=3)(np.clip(grid_lat, lat[0], lat[-1]))
    from_grid = make_interp_spline(grid_lat[::-1], np.eye(grid_lat.size)[::-1], k=3)(
        np.array(lat_key))
    return _Globe(to_grid, from_grid, lon.size)


def t21_truncate(field_asc, ntrunc: int = 21) -> np.ndarray:
    """Triangular truncation T<ntrunc> of one hemisphere, reflected evenly across the equator.

    Souders et al. (2014) apply T21 to the envelope to remove scales too small to belong to a
    wave packet. ``field_asc`` is ``(nlat, nlon)`` with the pole last and is taken to be half of
    a regular grid that includes the poles. The result keeps that shape and orientation.
    """
    half = np.asarray(field_asc, dtype=float)
    n_lat, n_lon = half.shape
    sh = _transform(ntrunc, 2 * n_lat, n_lon)
    globe = np.concatenate([half[::-1], half], axis=0)
    return sh.synth(sh.analys(np.ascontiguousarray(globe)))[:n_lat][::-1]


# --- amplitude fields --------------------------------------------------------------------------


def _check(v: xr.DataArray) -> None:
    if v.dims != DIMS:
        raise ValueError(f"expected dimensions {DIMS}, got {v.dims}")


def compute_rwp_envelope(v, wavenumber_range: tuple[int, int] = (3, 11)) -> np.ndarray:
    """Zimin et al. (2003) envelope along the last axis, which must be a full latitude circle.

    The field is limited to the zonal wavenumbers of ``wavenumber_range`` and the envelope is the
    magnitude of its analytic signal.
    """
    v = np.asarray(v, dtype=float)
    n_lon = v.shape[-1]
    k = np.abs(np.fft.fftfreq(n_lon, d=1.0 / n_lon))
    keep = (k >= wavenumber_range[0]) & (k <= wavenumber_range[1])
    return np.abs(hilbert(np.fft.ifft(np.fft.fft(v, axis=-1) * keep, axis=-1).real, axis=-1))


@dataclass(frozen=True)
class Monogenic:
    """Envelope that does not depend on the direction of the wave (plan §3.6).

    With f the field limited to ``total_wavenumbers`` n, and χ the same field with each harmonic
    divided by √(n(n+1)), the amplitude is √(f² + |∇χ|²) on the unit sphere. For a locally plane
    wave f and |∇χ| are in quadrature, whatever its direction. Needs SHTns, and a field that
    reaches from the equator to a pole.
    """

    total_wavenumbers: tuple[int, int] = (4, 24)
    truncation: int = 42

    def _parts(self, v: xr.DataArray):
        _check(v)
        globe = _Globe.for_grid(v.latitude.values, v.longitude.values)
        sh = globe.transform(self.truncation)
        n = sh.l.astype(float)
        low, high = self.total_wavenumbers
        band = (n >= low) & (n <= high)
        scale = np.where(band, 1.0 / np.sqrt(np.maximum(n * (n + 1.0), 1.0)), 0.0)
        for field in v.values:
            s = globe.analyse(field, self.truncation) * band
            d_colat, d_lon = sh.synth_grad(s * scale)
            yield globe, sh.synth(s), d_colat, d_lon

    def compute(self, v: xr.DataArray) -> xr.DataArray:
        """Amplitude of ``v``, in its units."""
        out = [g.from_grid @ np.sqrt(f**2 + a**2 + b**2) for g, f, a, b in self._parts(v)]
        return v.copy(data=np.maximum(np.stack(out), 0.0)).rename("amplitude")

    def orientation(self, v: xr.DataArray) -> xr.DataArray:
        """Direction of the wavevector in degrees from east, folded into [-90, 90).

        Not meaningful where two wave trains cross or the amplitude is small.
        """
        rows = np.abs(v.latitude.values[:, None] - np.linspace(
            90, -90, _Globe.for_grid(v.latitude.values, v.longitude.values).to_grid.shape[0]
        )).argmin(axis=1)
        out = [np.rad2deg(np.arctan2(-a, b))[rows] for _, _, a, b in self._parts(v)]
        return v.copy(data=(np.stack(out) + 90.0) % 180.0 - 90.0).rename("orientation")


@dataclass(frozen=True)
class ZiminZonal:
    """The zonal Hilbert envelope of Zimin et al. (2003), one latitude circle at a time."""

    wavenumbers: tuple[int, int] = (3, 11)

    def compute(self, v: xr.DataArray) -> xr.DataArray:
        """Amplitude of ``v``, in its units."""
        _check(v)
        return v.copy(data=compute_rwp_envelope(v.values, self.wavenumbers)).rename("amplitude")


# --- smoothing ---------------------------------------------------------------------------------


def temporal_running_mean(stack: np.ndarray, hours: float, time_values) -> np.ndarray:
    """Mean over the ``hours`` centred on each time, of the series joined by straight lines.

    Near the ends of the series the window shrinks on both sides alike. Together with the straight
    lines this keeps a steadily moving packet where it is, whatever the time steps and even if
    some are missing; a mean over a fixed number of samples would displace it.
    """
    times = np.asarray(time_values)
    t = (times - times[0]) / np.timedelta64(1, "s") / 3600.0
    if not hours or hours <= 0 or t.size < 2:
        return stack
    weights = np.zeros((t.size, t.size))
    for i, now in enumerate(t):
        reach = min(hours / 2.0, now - t[0], t[-1] - now)
        if reach <= 0:
            weights[i, i] = 1.0
            continue
        inside = t[(t > now - reach) & (t < now + reach)]
        nodes = np.concatenate([[now - reach], inside, [now + reach]])
        step = np.diff(nodes)
        share = (np.append(step, 0.0) + np.append(0.0, step)) / (4.0 * reach)
        after = np.clip(np.searchsorted(t, nodes), 1, t.size - 1)
        part = (nodes - t[after - 1]) / (t[after] - t[after - 1])
        np.add.at(weights[i], after, share * part)
        np.add.at(weights[i], after - 1, share * (1.0 - part))
    return np.tensordot(weights, stack, axes=(1, 0))


def _gaussian(field: np.ndarray, lat: np.ndarray, lon: np.ndarray, sigma_km: float) -> np.ndarray:
    """Gaussian of constant width in km, so that it covers more longitude near the pole."""
    d_lat, d_lon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    out = gaussian_filter1d(field, sigma_km / KM_PER_DEG / d_lat, axis=1, mode="nearest")
    # exp(-(k sigma)²/2) along each latitude circle, sigma being in radians of longitude there
    sigma = np.deg2rad(sigma_km / KM_PER_DEG) / np.maximum(np.cos(np.deg2rad(lat)), 0.1)
    k = np.arange(lon.size // 2 + 1)
    if not np.isclose(d_lon * lon.size, 360.0, atol=0.1):
        raise ValueError("Gaussian smoothing needs longitudes around the globe")
    response = np.exp(-0.5 * np.outer(sigma, k) ** 2)
    return np.fft.irfft(np.fft.rfft(out, axis=2) * response, n=lon.size, axis=2)


def smooth(amplitude: xr.DataArray, spatial: str = "t21", hours: float = 24.0,
           sigma_km: float = 800.0) -> xr.DataArray:
    """Smooth an amplitude field in space, then in time.

    Args:
        amplitude: Field with dimensions (time, latitude, longitude).
        spatial: ``"t<N>"`` for triangular truncation at N (needs SHTns), ``"gaussian"``, or
            ``"none"``.
        hours: Length of the centred running mean; 0 for none.
        sigma_km: Width of the Gaussian.
    """
    _check(amplitude)
    lat, lon = amplitude.latitude.values, amplitude.longitude.values
    data = amplitude.values
    if spatial.startswith("t") and spatial[1:].isdigit():
        n = int(spatial[1:])
        globe = _Globe.for_grid(lat, lon)
        sh = globe.transform(n)
        data = np.stack([globe.from_grid @ sh.synth(globe.analyse(f, n)) for f in data])
    elif spatial == "gaussian":
        data = _gaussian(data, lat, lon, sigma_km)
    elif spatial != "none":
        raise ValueError(f"spatial smoothing must be 't<N>', 'gaussian' or 'none', not {spatial!r}")
    return amplitude.copy(data=temporal_running_mean(data, hours, amplitude.time.values))


def has_shtns() -> bool:
    """Whether the spherical harmonic backend is installed."""
    from importlib.util import find_spec

    return find_spec("shtns") is not None


def make_field(name: str, *, total_wavenumbers: Sequence[int] = (4, 24), truncation: int = 42,
               zonal_wavenumbers: Sequence[int] = (3, 11)) -> AmplitudeField:
    """The amplitude field called ``name`` in :class:`~waper.interface.api.WaperConfig`."""
    if name == "monogenic":
        return Monogenic((total_wavenumbers[0], total_wavenumbers[1]), truncation)
    if name == "zimin_zonal":
        return ZiminZonal((zonal_wavenumbers[0], zonal_wavenumbers[1]))
    raise ValueError(f"unknown amplitude field {name!r}: 'monogenic' or 'zimin_zonal'")
