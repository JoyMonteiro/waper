"""Packet objects that render themselves and state their own truth.

``KinematicPacket`` (Tier K) is told how to move:

    v = A(t) · G(Δλ / L(t)) · M(Δφ / W(t)) · cos(θ),   θ = k(t) [Δλ − tilt(t) Δφ] + Φ(t)

with Δλ the longitude from the packet centre λ_p(t) = λ_0 + ∫ c_g dt, Δφ the latitude from the
packet's axis, and Φ(t) = Φ_0 + ∫ k (c_g − c_p) dt. For a constant wavenumber this is
cos(k(λ − λ_0) − k c_p t + ...), the form in the plan; written this way the crest at the centre
moves at c_p even while k changes.

Speeds are in m/s along the packet's latitude circle, angles in degrees, time in hours from the
start of the scene.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

EARTH_RADIUS_M = 6.371e6

TimeFunction = Callable[[np.ndarray], np.ndarray]
Param = float | TimeFunction

#: Lineage rows are kept while the crest carries at least this share of the packet amplitude.
LINEAGE_FLOOR = 0.1


def deg_per_hour(speed_ms, lat_deg):
    """Longitude rate (degrees per hour) of a zonal speed at a latitude."""
    return np.rad2deg(
        np.asarray(speed_ms) * 3600.0 / (EARTH_RADIUS_M * np.cos(np.deg2rad(lat_deg)))
    )


def wrap180(dlon):
    """Longitude difference folded into [-180, 180)."""
    return (np.asarray(dlon) + 180.0) % 360.0 - 180.0


def half_max_gaussian(x):
    """Gaussian of ``x`` that is 1 at 0 and one half at 1."""
    return np.exp(-np.log(2.0) * np.asarray(x) ** 2)


def _at(value: Param, hours: np.ndarray) -> np.ndarray:
    raw = value(hours) if callable(value) else value
    return np.broadcast_to(np.asarray(raw, dtype=float), hours.shape).astype(float)


@dataclass
class PacketTrack:
    """Centre, size and amplitude of one packet at a set of times."""

    lon: np.ndarray  # degrees, continuous in time (not wrapped)
    lat: np.ndarray
    half_width: np.ndarray
    lat_half: np.ndarray
    amplitude: np.ndarray


class Packet(Protocol):
    """What a scene needs from a packet."""

    @property
    def packet_id(self) -> int:
        """Identity in the truth tables."""
        ...

    @property
    def truth_start(self) -> float:
        """Hour from which the packet counts."""
        ...

    @property
    def truth_end(self) -> float:
        """Hour after which it does not."""
        ...

    def render(self, hours: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Return ``v`` with shape (time, latitude, longitude)."""
        ...

    def track(self, hours: np.ndarray) -> PacketTrack:
        """Return the true centre, size and amplitude."""
        ...

    def crests(self, hours: np.ndarray) -> list[tuple[int, int, float, float, float]]:
        """Return rows ``(time index, crest number, lon, lat, signed amplitude)``."""
        ...


@dataclass(frozen=True)
class KinematicPacket:
    """A packet whose centre, phase and shape are prescribed functions of time.

    Attributes:
        packet_id: Identity in the truth tables.
        lon0: Centre longitude at hour 0.
        lat0: Latitude of the packet centre; may be a function of time.
        c_g: Group speed (m/s).
        c_p: Phase speed (m/s) at the packet centre.
        wavenumber: Zonal wavenumber of the carrier.
        amplitude: Peak amplitude (m/s).
        half_width: Longitude distance at which the envelope halves.
        lat_half: Latitude distance at which the envelope halves.
        phase0: Carrier phase at the centre at hour 0, in degrees of phase.
        phase_tilt: Degrees of longitude a crest line shifts per degree of latitude.
        axis_slope: Degrees of latitude the packet axis climbs per degree of longitude.
        meander: Latitude offset of the axis as a function of longitude.
        zonal_shape: Replaces the Gaussian: a function of (longitude from centre, hours).
        meridional_shape: Replaces the Gaussian: a function of the latitude from the axis.
        crest_factor: Multiplies each crest or trough: a function of (crest number, hours).
        trough_ratio: How many times deeper troughs are than ridges, at fixed mean amplitude.
        truth_start: Hour from which the packet counts as a packet of its own.
        truth_end: Hour after which it no longer does.
        truth_amplitude: Overrides the amplitude stated in the truth table.
    """

    packet_id: int
    lon0: float
    lat0: Param
    c_g: Param
    c_p: Param
    wavenumber: Param
    amplitude: Param
    half_width: Param = 25.0
    lat_half: Param = 10.0
    phase0: float = 0.0
    phase_tilt: Param = 0.0
    axis_slope: Param = 0.0
    meander: Callable[[np.ndarray], np.ndarray] | None = None
    zonal_shape: Callable[[np.ndarray, float], np.ndarray] | None = None
    meridional_shape: Callable[[np.ndarray], np.ndarray] | None = None
    crest_factor: Callable[[np.ndarray, float], np.ndarray] | None = None
    trough_ratio: float = 1.0
    truth_start: float = -np.inf
    truth_end: float = np.inf
    truth_amplitude: Param | None = None

    def _integrate(self, rate: TimeFunction, hours: np.ndarray) -> np.ndarray:
        """Integral of ``rate`` (per hour) from hour 0, trapezoidal at quarter hours."""
        grid = np.arange(0.0, float(hours.max()) + 0.5, 0.25)
        values = rate(grid)
        total = np.concatenate([[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * 0.25)])
        return np.interp(hours, grid, total)

    def centre(self, hours: np.ndarray) -> np.ndarray:
        """Centre longitude, continuous in time."""
        return self.lon0 + self._integrate(
            lambda t: deg_per_hour(_at(self.c_g, t), _at(self.lat0, t)), hours
        )

    def phase(self, hours: np.ndarray) -> np.ndarray:
        """Carrier phase at the centre, in radians."""
        return np.deg2rad(self.phase0) + self._integrate(
            lambda t: _at(self.wavenumber, t)
            * np.deg2rad(deg_per_hour(_at(self.c_g, t) - _at(self.c_p, t), _at(self.lat0, t))),
            hours,
        )

    def _axis(self, dlon, lon, lat0: float, slope: float):
        axis = lat0 + slope * dlon
        return axis if self.meander is None else axis + self.meander(lon)

    def _zonal(self, dlon, hour: float, half_width: float):
        if self.zonal_shape is not None:
            return self.zonal_shape(dlon, hour)
        return half_max_gaussian(dlon / half_width)

    def _crest_scale(self, number, hour: float):
        """Amplitude factor of crest ``number`` (even: ridge of v, odd: trough)."""
        mean = 0.5 * (1.0 + self.trough_ratio)
        scale = np.where(number % 2 == 0, 1.0, self.trough_ratio) / mean
        return scale if self.crest_factor is None else scale * self.crest_factor(number, hour)

    def envelope(self, hours: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Amplitude without the carrier or any per-crest factor."""
        return self._draw(hours, lat, lon, carrier=False)

    def render(self, hours: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Return ``v`` with shape (time, latitude, longitude)."""
        return self._draw(hours, lat, lon, carrier=True)

    def _draw(self, hours, lat, lon, *, carrier: bool) -> np.ndarray:
        hours = np.asarray(hours, dtype=float)
        centre, phase = self.centre(hours), self.phase(hours)
        amp, k = _at(self.amplitude, hours), _at(self.wavenumber, hours)
        lat0, slope = _at(self.lat0, hours), _at(self.axis_slope, hours)
        width, height = _at(self.half_width, hours), _at(self.lat_half, hours)
        tilt = _at(self.phase_tilt, hours)
        out = np.zeros((hours.size, lat.size, lon.size), dtype=np.float32)
        for i, hour in enumerate(hours):
            if amp[i] == 0:
                continue
            dlon = wrap180(lon - centre[i])
            dlat = lat[:, None] - self._axis(dlon, lon, lat0[i], slope[i])[None, :]
            shape = (
                half_max_gaussian(dlat / height[i])
                if self.meridional_shape is None
                else self.meridional_shape(dlat)
            )
            field = amp[i] * self._zonal(dlon, hour, width[i])[None, :] * shape
            if carrier:
                theta = k[i] * np.deg2rad(dlon[None, :] - tilt[i] * dlat) + phase[i]
                number = np.round(theta / np.pi).astype(int)
                field = field * np.cos(theta) * self._crest_scale(number, hour)
            out[i] = field
        return out

    def track(self, hours: np.ndarray) -> PacketTrack:
        """Return the true centre, size and amplitude."""
        hours = np.asarray(hours, dtype=float)
        lon = self.centre(hours)
        lat = _at(self.lat0, hours)
        if self.meander is not None:
            lat = lat + self.meander(lon % 360.0)
        stated = self.amplitude if self.truth_amplitude is None else self.truth_amplitude
        return PacketTrack(
            lon, lat, _at(self.half_width, hours), _at(self.lat_half, hours), _at(stated, hours)
        )

    def crests(self, hours: np.ndarray) -> list[tuple[int, int, float, float, float]]:
        """Return rows ``(time index, crest number, lon, lat, signed amplitude)``."""
        hours = np.asarray(hours, dtype=float)
        centre, phase = self.centre(hours), self.phase(hours)
        amp, k = _at(self.amplitude, hours), _at(self.wavenumber, hours)
        lat0, slope = _at(self.lat0, hours), _at(self.axis_slope, hours)
        width = _at(self.half_width, hours)
        rows = []
        for i, hour in enumerate(hours):
            reach = np.deg2rad(180.0) * k[i]
            numbers = np.arange(
                np.ceil((phase[i] - reach) / np.pi), np.floor((phase[i] + reach) / np.pi) + 1
            ).astype(int)
            dlon = np.rad2deg((numbers * np.pi - phase[i]) / k[i])
            inside = (dlon >= -180.0) & (dlon < 180.0)
            numbers, dlon = numbers[inside], dlon[inside]
            weight = self._zonal(dlon, hour, width[i])
            lon = centre[i] + dlon
            lat = np.broadcast_to(self._axis(dlon, lon % 360.0, lat0[i], slope[i]), dlon.shape)
            signed = amp[i] * weight * self._crest_scale(numbers, hour) * (-1.0) ** (numbers % 2)
            rows += [
                (i, int(n), float(x), float(y), float(s))
                for n, x, y, s, w in zip(numbers, lon, lat, signed, weight, strict=True)
                if w >= LINEAGE_FLOOR
            ]
        return rows
