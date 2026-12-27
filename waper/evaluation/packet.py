"""Adapter for the packet tracker."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import xarray as xr

from waper.interface.api import Waper, WaperConfig
from waper.tracking.packets import PacketTracks

from .legacy import default_config
from .trackset import STEP_COLUMNS, TrackSet


def packet_trackset(tracks: PacketTracks) -> TrackSet:
    """Steps (coasted ones included), merges and splits of the packet tracker."""
    events = tracks.events[tracks.events.kind.isin(["merge", "split"])]
    return TrackSet(tracks.steps[STEP_COLUMNS].copy(), events.reset_index(drop=True))


@dataclass(frozen=True)
class PacketTracker:
    """``Waper.track_packets`` behind the benchmark's interface."""

    waper_config: WaperConfig = field(default_factory=default_config)
    name: str = "packets"

    def config(self) -> dict[str, Any]:
        """The full ``WaperConfig``."""
        return dataclasses.asdict(self.waper_config)

    def scaled(self, factor: float) -> PacketTracker:
        """Every threshold in m/s of amplitude times ``factor``."""
        c = self.waper_config
        keep = c.marker_persistence_keep
        return dataclasses.replace(self, waper_config=dataclasses.replace(
            c, marker_floor=c.marker_floor * factor,
            marker_persistence=c.marker_persistence * factor,
            marker_persistence_keep=None if keep is None else keep * factor))

    def mirrored(self) -> PacketTracker:
        """The configuration for the other hemisphere."""
        c = self.waper_config
        return dataclasses.replace(self, waper_config=dataclasses.replace(
            c, min_latitude=-c.max_latitude, max_latitude=-c.min_latitude,
            hemisphere="south" if c.hemisphere == "north" else "north"))

    def tracks(self, v: xr.DataArray) -> PacketTracks:
        """Everything the tracker returns, for looking at."""
        return Waper.from_config(xr.Dataset({"v": v}), self.waper_config).track_packets()

    def run(self, v: xr.DataArray) -> TrackSet:
        """Track ``v`` (time, latitude, longitude)."""
        return packet_trackset(self.tracks(v))
