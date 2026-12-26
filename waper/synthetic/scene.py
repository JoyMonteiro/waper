"""Put packets on a grid and collect their truth into a :class:`Scene`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from .packets import Packet
from .truth import (
    DONT_CARE_FRACTION,
    EVENT_COLUMNS,
    LINEAGE_COLUMNS,
    PACKET_COLUMNS,
    Truth,
)

EPOCH = np.datetime64("2000-01-01T00", "ns")

#: The legacy tracker keeps extrema of at least 20 m/s, so a packet above this is one both
#: trackers are expected to see.
DEFAULT_DETECTION_LEVEL = 20.0


def to_time(hours) -> np.ndarray:
    """Hours since the start of the scene as ``datetime64[ns]``."""
    seconds = np.round(np.asarray(hours, dtype=float) * 3600.0).astype("int64")
    return EPOCH + seconds.astype("timedelta64[s]").astype("timedelta64[ns]")


@dataclass(frozen=True)
class Grid:
    """Sampling of a scene: cell centres, latitude descending, one hemisphere.

    ``at_hours`` replaces the regular time axis, for scenes with irregular sampling.
    """

    days: float = 8.0
    res: float = 2.5
    dt_hours: float = 6.0
    hemisphere: Literal["north", "south"] = "north"
    at_hours: tuple[float, ...] | None = None

    @property
    def hours(self) -> np.ndarray:
        """Sampling times in hours from the start of the scene."""
        if self.at_hours is not None:
            return np.asarray(self.at_hours, dtype=float)
        return np.arange(0.0, self.days * 24.0 + 1e-6, self.dt_hours)

    @property
    def abs_lat(self) -> np.ndarray:
        """Distance of each row from the equator, in degrees, poleward row first."""
        return np.arange(90.0 - self.res / 2, 0.0, -self.res)

    @property
    def lon(self) -> np.ndarray:
        """Longitudes in [0, 360)."""
        return np.arange(0.0, 360.0, self.res)


@dataclass
class Scene:
    """A rendered field together with the truth about it."""

    name: str
    v: xr.DataArray
    truth: Truth
    detection_level: float = DEFAULT_DETECTION_LEVEL
    meta: dict[str, Any] = field(default_factory=dict)


def _packet_frames(packets: Sequence[Packet], hours: np.ndarray, level: float):
    packet_rows, lineage_rows = [], []
    for p in packets:
        alive = hours[(hours >= p.truth_start) & (hours <= p.truth_end)]
        if alive.size == 0:
            continue
        track, times = p.track(alive), to_time(alive)
        packet_rows.append(pd.DataFrame({
            "packet_id": p.packet_id, "time": times, "lon_c": track.lon % 360.0,
            "lat_c": track.lat, "half_width_deg": track.half_width,
            "lat_half_deg": track.lat_half, "amplitude": track.amplitude,
            "detectable": track.amplitude > level,
            "dont_care": np.abs(track.amplitude / level - 1.0) <= DONT_CARE_FRACTION,
        }))
        crests = p.crests(alive)
        lineage_rows.append(pd.DataFrame({
            "lineage_id": [f"{p.packet_id}:{n}" for _, n, *_ in crests],
            "packet_id": p.packet_id,
            "time": times[[i for i, *_ in crests]],
            "lon": np.array([c[2] for c in crests], dtype=float) % 360.0,
            "lat": np.array([c[3] for c in crests], dtype=float),
            "signed_amplitude": np.array([c[4] for c in crests], dtype=float),
        }))
    return (
        pd.concat(packet_rows, ignore_index=True)
        if packet_rows else pd.DataFrame(columns=PACKET_COLUMNS),
        pd.concat(lineage_rows, ignore_index=True)
        if lineage_rows else pd.DataFrame(columns=LINEAGE_COLUMNS),
    )


def _crossings(p: Packet, start: float, end: float, level: float):
    """First hour the packet is above the level, and last; ``None`` if beyond the scene."""
    t0, t1 = max(start, p.truth_start), min(end, p.truth_end)
    if t1 <= t0:
        return None, None
    fine = np.linspace(t0, t1, max(2, int((t1 - t0) * 10) + 1))
    amp = p.track(fine).amplitude
    above = np.nonzero(amp > level)[0]
    if above.size == 0:
        return None, None
    i, j = above[0], above[-1]
    first = last = None
    if i > 0:
        first = fine[i - 1] + (level - amp[i - 1]) / (amp[i] - amp[i - 1]) * (fine[i] - fine[i - 1])
    elif p.truth_start > start:
        first = p.truth_start
    if j < fine.size - 1:
        last = fine[j] + (amp[j] - level) / (amp[j] - amp[j + 1]) * (fine[j + 1] - fine[j])
    elif p.truth_end < end:
        last = p.truth_end
    return first, last


def compose(
    name: str,
    packets: Sequence[Packet],
    grid: Grid,
    *,
    background: np.ndarray | None = None,
    events: Sequence[tuple[float, str, int, int]] = (),
    detection_level: float = DEFAULT_DETECTION_LEVEL,
    meta: dict[str, Any] | None = None,
) -> Scene:
    """Render packets plus a background and assemble the truth tables.

    Args:
        name: Name of the scene.
        packets: The packets to superpose.
        grid: Where and when to sample them.
        background: Field added to the packets, shaped (time, latitude, longitude).
        events: Merges and splits as ``(hour, kind, packet_id, other_packet_id)``. Genesis
            and lysis are derived from the amplitudes.
        detection_level: Amplitude (m/s) above which a packet should be found.
        meta: Anything worth keeping with the scene.
    """
    hours, abs_lat, lon = grid.hours, grid.abs_lat, grid.lon
    v = np.zeros((hours.size, abs_lat.size, lon.size), dtype=np.float32)
    for p in packets:
        v += p.render(hours, abs_lat, lon)
    if background is not None:
        v += background.astype(np.float32)

    # sampling times can repeat (scenario S35); the truth lists each once
    packet_table, lineage_table = _packet_frames(packets, np.unique(hours), detection_level)

    rows: list[tuple[Any, str, int, int | None]] = [
        (to_time(h), kind, a, b) for h, kind, a, b in events if hours.min() <= h <= hours.max()
    ]
    born = {a for _, kind, a, _ in events if kind == "split"}
    absorbed = {a for _, kind, a, _ in events if kind == "merge"}
    for p in packets:
        first, last = _crossings(p, hours.min(), hours.max(), detection_level)
        if first is not None and p.packet_id not in born:
            rows.append((to_time(first), "genesis", p.packet_id, None))
        if last is not None and p.packet_id not in absorbed:
            rows.append((to_time(last), "lysis", p.packet_id, None))
    event_table = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for table in (packet_table, lineage_table, event_table):
        table["time"] = pd.to_datetime(table["time"]).astype("datetime64[ns]")
    event_table = event_table.sort_values("time", ignore_index=True)

    if grid.hemisphere == "south":
        v, lat = v[:, ::-1], -abs_lat[::-1]
        packet_table["lat_c"] *= -1
        lineage_table["lat"] *= -1
    else:
        lat = abs_lat
    field_ = xr.DataArray(
        v, dims=["time", "latitude", "longitude"],
        coords={"time": to_time(hours), "latitude": lat, "longitude": lon},
        name="v", attrs={"units": "m s**-1"},
    )
    truth = Truth(packet_table, lineage_table, event_table)
    truth.validate()
    return Scene(name, field_, truth, detection_level, dict(meta or {}))
