"""From ``v`` and a configuration to packet tracks (plan §4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from .amplitude import DIMS, make_field, smooth
from .linking import LinkSettings, link
from .markers import find_markers

if TYPE_CHECKING:
    from waper.interface.api import WaperConfig


@dataclass
class PacketTracks:
    """Result of :meth:`waper.interface.api.Waper.track_packets`.

    Attributes:
        steps: One row per track and timestep: ``track_id, time, lon, lat, amplitude,
            persistence, coasted``. A coasted step had no marker; its position is the expected
            one and its amplitude is missing.
        events: ``time, kind, track_id, other_track_id``, the kind being ``genesis``, ``lysis``,
            ``merge`` (``track_id`` ends in ``other_track_id``) or ``split`` (``track_id`` is
            born from ``other_track_id``). A track that is there at the first or last timestep
            has no genesis or lysis.
        basins: ``track_id`` of each pixel (time, latitude, longitude), 0 for none. A basin says
            which packet a place belongs to. It is not the extent of the packet.
        amplitude: The smoothed amplitude field the markers were found in, on the same grid.
    """

    steps: pd.DataFrame
    events: pd.DataFrame
    basins: xr.DataArray
    amplitude: xr.DataArray


def track_packets(v: xr.DataArray, config: WaperConfig) -> PacketTracks:
    """Track the wave packets of one hemisphere.

    Args:
        v: The field with dimensions (time, latitude, longitude). The default amplitude field
            needs it to reach from the equator to the pole; if it holds both hemispheres, both
            are used for the amplitude and that of ``config.hemisphere`` is tracked.
        config: Uses ``hemisphere``, the latitude bound nearest the equator and the packet
            settings.
    """
    v = v.transpose(*DIMS)
    if (np.diff(v.time.values) <= np.timedelta64(0)).any():
        raise ValueError("time must increase from step to step")
    field = make_field(
        config.amplitude_field, total_wavenumbers=config.monogenic_wavenumbers,
        truncation=config.monogenic_truncation, zonal_wavenumbers=config.envelope_wavenumbers)
    amplitude = smooth(field.compute(v), config.spatial_smoothing, config.smoothing_hours)
    north = config.hemisphere == "north"
    amplitude = amplitude.isel(latitude=(v.latitude.values >= 0) == north)
    if amplitude.latitude.size == 0:
        raise ValueError(f"no latitudes in the {config.hemisphere}ern hemisphere")

    bounds = [abs(x) for x in (config.min_latitude, config.max_latitude) if x is not None]
    lat, lon = amplitude.latitude.values, amplitude.longitude.values
    keep = config.marker_persistence_keep
    markers = [
        find_markers(
            e, lat, lon, floor=config.marker_floor, lat_max=config.marker_lat_max,
            persistence=config.marker_persistence / 2 if keep is None else keep,
            lat_min=min(bounds, default=0.0))
        for e in amplitude.values
    ]
    out = link(markers, v.time.values, lat, lon, LinkSettings(
        config.marker_persistence, config.link_vmax, config.link_r0_km, config.max_gap_hours))
    return PacketTracks(out.steps, out.events, amplitude.copy(data=out.basins).rename("track_id"),
                        amplitude)
