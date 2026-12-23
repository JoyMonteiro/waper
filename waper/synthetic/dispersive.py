"""Tier D packets: zonal harmonics that obey the barotropic Rossby dispersion relation.

    v = M(φ) · Re z,   z = Σ_s a_s exp(i [s (λ − λ_0) − ω(s) (t − t_focus)])
    c_p(s) = U − β a² cos²φ_0 / (s² + l²),   ω(s) = s c_p(s) / (a cos φ_0)

with s the zonal and l the meridional wavenumber on the latitude circle φ_0. Nothing about the
packet's motion is prescribed: its group speed, spreading and chirp come out of the sum, and
the exact envelope is |z|. At ``focus_hour`` all harmonics are in phase at λ_0, so the packet is
narrowest and strongest there; before it, the packet focuses, and after it, it spreads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .packets import (
    EARTH_RADIUS_M,
    LINEAGE_FLOOR,
    PacketTrack,
    deg_per_hour,
    half_max_gaussian,
    wrap180,
)

_OMEGA = 7.292e-5
_MAX_WAVENUMBER = 24


@dataclass(frozen=True)
class DispersivePacket:
    """A packet whose motion and spreading emerge from dispersion.

    Attributes:
        packet_id: Identity in the truth tables.
        lon0: Longitude of the envelope peak at ``focus_hour``.
        lat0: Latitude of the packet.
        amplitude: Peak amplitude (m/s) at ``focus_hour``.
        wavenumber: Central zonal wavenumber.
        bandwidth: Standard deviation of the harmonic amplitudes, in wavenumbers.
        mean_flow: U (m/s).
        meridional_wavenumber: l, in the same units as the zonal wavenumber.
        focus_hour: Hour at which the packet is narrowest.
        lat_half: Latitude distance at which the envelope halves.
        decay_hours: e-folding time of an extra loss of amplitude away from ``focus_hour``.
            Dispersion alone takes well over ten days to halve a packet.
        truth_start: Hour from which the packet counts.
        truth_end: Hour after which it does not.
    """

    packet_id: int
    lon0: float
    lat0: float
    amplitude: float
    wavenumber: float = 6.0
    bandwidth: float = 1.5
    mean_flow: float = 15.0
    meridional_wavenumber: float = 2.0
    focus_hour: float = 0.0
    lat_half: float = 10.0
    decay_hours: float = np.inf
    truth_start: float = -np.inf
    truth_end: float = np.inf

    def phase_speed(self, s=None):
        """Phase speed (m/s) of wavenumber ``s`` (default: the central one)."""
        s = self.wavenumber if s is None else np.asarray(s, dtype=float)
        return self.mean_flow - self._beta() / (s**2 + self.meridional_wavenumber**2)

    def group_speed(self, s=None):
        """Group speed (m/s), d(s c_p)/ds."""
        s = self.wavenumber if s is None else np.asarray(s, dtype=float)
        l2 = self.meridional_wavenumber**2
        return self.mean_flow + self._beta() * (s**2 - l2) / (s**2 + l2) ** 2

    def _beta(self) -> float:
        cos = np.cos(np.deg2rad(self.lat0))
        return float(2 * _OMEGA * cos / EARTH_RADIUS_M * EARTH_RADIUS_M**2 * cos**2)

    def _signal(self, hours: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Complex z with shape (time, longitude)."""
        s = np.arange(1, _MAX_WAVENUMBER + 1)
        a = np.exp(-0.5 * ((s - self.wavenumber) / self.bandwidth) ** 2)
        a = self.amplitude * a / a.sum()
        omega = s * np.deg2rad(deg_per_hour(self.phase_speed(s), self.lat0))  # per hour
        since = np.asarray(hours, dtype=float) - self.focus_hour
        in_time = np.exp(-1j * np.outer(since, omega)) * np.exp(
            -np.abs(since) / self.decay_hours
        )[:, None]
        in_space = np.exp(1j * np.outer(s, np.deg2rad(lon - self.lon0)))
        return (in_time * a) @ in_space

    def render(self, hours: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Return ``v`` with shape (time, latitude, longitude)."""
        shape = half_max_gaussian((lat - self.lat0) / self.lat_half)
        z = self._signal(hours, lon).real
        return (z[:, None, :] * shape[None, :, None]).astype(np.float32)

    def _follow(self, hours: np.ndarray):
        """Envelope peak, half-width and the signal on longitudes centred on the peak."""
        offset = np.arange(-180.0, 180.0, 0.25)
        zero = offset.size // 2
        first_guess = self.lon0 + deg_per_hour(self.group_speed(), self.lat0) * (
            hours - self.focus_hour
        )
        lon, width, amp, signals = [], [], [], []
        for hour, guess in zip(hours, first_guess, strict=True):
            env = np.abs(self._signal(np.array([hour]), guess + offset)[0])
            near = np.abs(offset) <= 60.0
            i = int(np.nonzero(near)[0][env[near].argmax()])
            y0, y1, y2 = env[i - 1], env[i], env[i + 1]
            peak = guess + offset[i] + 0.25 * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            z = self._signal(np.array([hour]), peak + offset)[0]
            env = np.abs(z)
            top = env[zero]
            east = np.argmax(np.append(env[zero:], 0.0) < top / 2)
            west = np.argmax(np.append(env[zero::-1], 0.0) < top / 2)
            lon.append(peak)
            width.append(0.125 * (east + west))
            amp.append(top)
            signals.append(z)
        return offset, np.array(lon), np.array(width), np.array(amp), np.array(signals)

    def track(self, hours: np.ndarray) -> PacketTrack:
        """Return the true centre, size and amplitude, read off the exact envelope."""
        hours = np.asarray(hours, dtype=float)
        _, lon, width, amp, _ = self._follow(hours)
        flat = np.ones(hours.size)
        return PacketTrack(lon, self.lat0 * flat, width, self.lat_half * flat, amp)

    def crests(self, hours: np.ndarray) -> list[tuple[int, int, float, float, float]]:
        """Return rows ``(time index, crest number, lon, lat, signed amplitude)``.

        Crests are numbered by the phase of z, followed hour by hour at the envelope peak so
        that a number stays with the same crest.
        """
        hours = np.asarray(hours, dtype=float)
        steps = np.unique(np.concatenate([np.arange(hours.min(), hours.max(), 1.0), hours]))
        offset, lon, _, amp, z = self._follow(steps)
        zero = offset.size // 2
        centre_phase = np.unwrap(np.angle(z[:, zero]))
        rows = []
        for i, hour in enumerate(hours):
            n = int(np.searchsorted(steps, hour))
            theta = np.unwrap(np.angle(z[n]))
            theta += centre_phase[n] - theta[zero]
            env = np.abs(z[n])
            strong = env >= LINEAGE_FLOOR * amp[n]
            # the contiguous stretch around the peak, where the phase is well defined
            lo = zero - int(np.argmax(np.append(~strong[zero::-1], True)))
            hi = zero + int(np.argmax(np.append(~strong[zero:], True)))
            part = slice(lo + 1, hi)
            numbers = np.floor(theta[part] / np.pi)
            for j in np.nonzero(np.diff(numbers) > 0)[0]:
                number = int(numbers[j + 1])
                a, b = theta[part][j], theta[part][j + 1]
                x = offset[part][j] + 0.25 * (number * np.pi - a) / (b - a)
                rows.append((
                    i, number, float(lon[n] + wrap180(x)), self.lat0,
                    float(np.interp(x, offset, env) * (-1.0) ** (number % 2)),
                ))
        return rows
