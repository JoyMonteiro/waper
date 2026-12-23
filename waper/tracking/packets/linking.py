"""Join markers into packet tracks, and record merges and splits (plan §4.2, C3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .markers import Markers

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = np.deg2rad(1.0) * EARTH_RADIUS_KM
STEP_COLUMNS = ["track_id", "time", "lon", "lat", "amplitude", "persistence", "coasted"]
EVENT_COLUMNS = ["time", "kind", "track_id", "other_track_id"]
#: Eastward speed assumed for a track seen once (m/s).
FIRST_GUESS_MS = 25.0
#: The motion of a track is the least-squares line through its positions of this many hours.
MOTION_HOURS = 24.0


@dataclass(frozen=True)
class LinkSettings:
    """What a link may span.

    Attributes:
        persistence: Persistence a marker needs to start a track; a lower one, that with which
            the markers were found, is enough to continue one.
        v_max: Greatest speed (m/s) of a marker relative to where its track is expected.
        r0_km: Distance allowed on top, for the jitter of a maximum.
        max_gap_hours: How long a track is carried on without a marker.
    """

    persistence: float = 5.0
    v_max: float = 60.0
    r0_km: float = 500.0
    max_gap_hours: float = 12.0


@dataclass
class LinkedTracks:
    """Tracks, events and basins.

    Attributes:
        steps: ``track_id, time, lon, lat, amplitude, persistence, coasted``. Where ``coasted``
            is true no marker was found and the position is the expected one.
        events: ``time, kind, track_id, other_track_id``. In a ``merge``, ``track_id`` ends in
            the basin of ``other_track_id``; in a ``split``, ``track_id`` is born in the basin
            that ``other_track_id`` had one step before. Every other birth and end is a
            ``genesis`` or ``lysis``.
        basins: (time, latitude, longitude) ``track_id`` of each pixel, 0 for none.
    """

    steps: pd.DataFrame
    events: pd.DataFrame
    basins: np.ndarray


@dataclass
class _Track:
    ident: int
    hours: list[float] = field(default_factory=list)
    lon: list[float] = field(default_factory=list)  # unwrapped
    lat: list[float] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    pending: list[tuple] = field(default_factory=list)  # coasted steps not yet confirmed
    merged_into: int = 0  # owner of the basin at the last position, one step after it
    missed_at: int = -1

    def expected(self, hour: float) -> tuple[float, float]:
        """Position at ``hour`` if the track keeps moving as it has."""
        t = np.array(self.hours)
        recent = t >= t[-1] - MOTION_HOURS
        t, lon, lat = t[recent], np.array(self.lon)[recent], np.array(self.lat)[recent]
        ahead = hour - t[-1]
        if t.size == 1:
            per_hour = FIRST_GUESS_MS * 3.6 / (KM_PER_DEG * np.cos(np.deg2rad(lat[-1])))
            return lon[-1] + per_hour * ahead, lat[-1]
        x = t - t.mean()
        slope = lambda y: float((x * (y - y.mean())).sum() / (x * x).sum())  # noqa: E731
        return lon[-1] + slope(lon) * ahead, float(np.clip(lat[-1] + slope(lat) * ahead, -89, 89))


def great_circle_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Distance in km between points in degrees, broadcasting."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    half = np.deg2rad(np.subtract(lon2, lon1)) / 2
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(half) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign(distance: np.ndarray, gate: np.ndarray) -> list[tuple[int, int]]:
    """Pairs (row, column) that minimise the summed distance; nothing beyond its row's gate.

    Leaving a row without a partner costs the widest gate, the same for every row. A track is
    therefore not sent to a far marker only to raise the number of pairs, and one that has been
    lost for a while, whose gate is wide, does not take the marker of one that has not.
    """
    n, m = distance.shape
    if n == 0 or m == 0:
        return []
    alone = np.where(np.eye(n, dtype=bool), gate.max(), 1e9)
    cost = np.hstack([np.where(distance <= gate[:, None], distance, 1e9), alone])
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if j < m]


def _at(basins: np.ndarray, lat: np.ndarray, lon: np.ndarray, where_lon: float,
        where_lat: float) -> int:
    row = int(np.abs(lat - where_lat).argmin())
    col = int(np.abs((lon - where_lon + 180.0) % 360.0 - 180.0).argmin())
    return int(basins[row, col])


def link(markers: Sequence[Markers], times, lat: np.ndarray, lon: np.ndarray,
         settings: LinkSettings | None = None) -> LinkedTracks:
    """Follow markers from step to step.

    Each track is expected where its recent motion takes it, and tracks and markers are paired so
    that the summed great-circle distance from the expected positions is smallest. A track
    without a marker is carried on for up to ``max_gap_hours``, then ends where it was last seen.
    """
    s = settings or LinkSettings()
    times = np.asarray(times).astype("datetime64[ns]")
    hours = (times - times[0]) / np.timedelta64(1, "h") if times.size else np.empty(0)
    if (np.diff(hours) <= 0).any():
        raise ValueError("times must increase from step to step")

    active: list[_Track] = []
    finished: list[_Track] = []
    events: list[tuple] = []
    basins = np.zeros((times.size, lat.size, lon.size), dtype=np.int32)

    def finish(track: _Track) -> None:
        finished.append(track)
        if track.missed_at < 0:
            return  # still there at the last step
        kind, other = ("merge", track.merged_into) if track.merged_into else ("lysis", 0)
        events.append((times[track.missed_at], kind, track.ident, other))

    for k, (now, found) in enumerate(zip(hours, markers, strict=True)):
        known = {t.ident for t in active}
        gone = np.array([now - t.hours[-1] for t in active])
        where = np.array([t.expected(now) for t in active]).reshape(-1, 2)
        distance = great_circle_km(where[:, :1], where[:, 1:], found.lon[None], found.lat[None])
        gate = s.v_max * 3.6 * gone + s.r0_km
        partner = dict(assign(distance, gate))

        names = np.zeros(len(found), dtype=np.int64)
        for i, j in partner.items():
            names[j] = active[i].ident
        born = [j for j in range(len(found)) if not names[j] and found.persistence[j] >= s.persistence]
        new: list[tuple[_Track, int]] = []
        for j in born:
            track = _Track(len(active) + len(finished) + len(new) + 1)
            names[j] = track.ident
            new.append((track, j))
        basins[k] = found.owners(names)

        still = []
        for i, track in enumerate(active):
            if i in partner:
                j = partner[i]
                track.rows += track.pending
                track.pending, track.merged_into, track.missed_at = [], 0, -1
                _see(track, k, now, found, j)
            else:
                if track.missed_at < 0:
                    track.missed_at = k
                    owner = _at(basins[k], lat, lon, track.lon[-1], track.lat[-1])
                    track.merged_into = owner if owner in known else 0
                if gone[i] > s.max_gap_hours:
                    finish(track)
                    continue
                track.pending.append((k, where[i, 0] % 360.0, where[i, 1], np.nan, np.nan, True))
            still.append(track)
        for track, j in new:
            _see(track, k, now, found, j)
            still.append(track)
            if k:
                parent = _at(basins[k - 1], lat, lon, found.lon[j], found.lat[j])
                events.append((times[k], "split" if parent else "genesis", track.ident, parent))
        active = still
    for track in active:
        finish(track)

    rows = [(t.ident, times[r[0]], *r[1:]) for t in sorted(finished, key=lambda t: t.ident)
            for r in t.rows]
    table = pd.DataFrame(events, columns=EVENT_COLUMNS).sort_values(
        ["time", "track_id"], kind="stable", ignore_index=True)
    return LinkedTracks(pd.DataFrame(rows, columns=STEP_COLUMNS), table, basins)


def _see(track: _Track, k: int, now: float, found: Markers, j: int) -> None:
    lon = float(found.lon[j])
    if track.lon:
        lon = track.lon[-1] + (lon - track.lon[-1] + 180.0) % 360.0 - 180.0
    track.hours.append(float(now))
    track.lon.append(lon)
    track.lat.append(float(found.lat[j]))
    track.rows.append((k, float(found.lon[j]), float(found.lat[j]), float(found.value[j]),
                       float(found.persistence[j]), False))
