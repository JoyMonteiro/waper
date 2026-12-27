"""The one table every tracker is reduced to before it is scored."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

STEP_COLUMNS = ["track_id", "time", "lon", "lat", "amplitude"]
EXTENT_COLUMNS = ["lon_west", "lon_east", "lat_south", "lat_north"]
EVENT_COLUMNS = ["time", "kind", "track_id", "other_track_id"]
LINEAGE_COLUMNS = ["track_id", "lineage_id", "time", "lon", "lat"]


def _require(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name}: missing column(s) {missing}")


@dataclass
class TrackSet:
    """Tracks, their events and optionally the crests attached to them.

    Attributes:
        steps: One row per track and timestep: ``track_id, time, lon, lat, amplitude`` and
            optionally the extent ``lon_west, lon_east, lat_south, lat_north``. ``lon_east`` is
            east of ``lon_west`` and may exceed 360, so their difference is the width.
        events: ``time, kind, track_id, other_track_id``. In a ``merge``, ``track_id`` ends in
            ``other_track_id``; in a ``split``, ``track_id`` is born from ``other_track_id``.
        lineages: Crests and troughs attached to tracks, for the phase-speed error.
    """

    steps: pd.DataFrame
    events: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=EVENT_COLUMNS))
    lineages: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        _require(self.steps, STEP_COLUMNS, "steps")
        _require(self.events, EVENT_COLUMNS, "events")
        if self.lineages is not None:
            _require(self.lineages, LINEAGE_COLUMNS, "lineages")
        self.steps = self.steps.sort_values(["track_id", "time"], kind="stable", ignore_index=True)
        self.steps["time"] = pd.to_datetime(self.steps["time"]).astype("datetime64[ns]")
        self.steps["lon"] = self.steps["lon"].astype(float) % 360.0
        if self.steps.duplicated(["track_id", "time"]).any():
            raise ValueError("steps: a track is at the same time twice")

    @property
    def has_extent(self) -> bool:
        """Whether the steps carry an extent."""
        return all(c in self.steps.columns for c in EXTENT_COLUMNS)

    @classmethod
    def empty(cls) -> TrackSet:
        """A tracker that found nothing."""
        return cls(pd.DataFrame(columns=STEP_COLUMNS))

    def with_steps(self, steps: pd.DataFrame) -> TrackSet:
        """The same events and lineages with other steps."""
        return TrackSet(steps, self.events, self.lineages)
