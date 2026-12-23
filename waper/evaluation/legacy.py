"""Adapter for the existing tracking graph: the benchmark's baseline, not to be tuned."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from waper.interface.api import Waper, WaperConfig
from waper.synthetic.packets import wrap180
from waper.tracking.tracking_graph import get_track_paths

from .trackset import EXTENT_COLUMNS, STEP_COLUMNS, TrackSet


def default_config() -> WaperConfig:
    """The defaults of ``Waper.__init__`` over 20-80°N."""
    return WaperConfig(
        debug=False, scalar_name="v", latitude_label="latitude", longitude_label="longitude",
        time_label="time", clip_value=2, extrema_threshold=10, max_latitude=80, min_latitude=20,
        node_pruning_threshold=20, edge_pruning_threshold=3e-5, max_edge_weight=1,
    )


def _extent(path, graph) -> tuple[float, float, float, float]:
    coords = np.array([graph.nodes[n]["coords"] for n in path], dtype=float)
    lon = coords[0, 0] + np.concatenate([[0.0], np.cumsum(wrap180(np.diff(coords[:, 0])))])
    west = lon.min() % 360.0
    return west, west + float(np.ptp(lon)), coords[:, 1].min(), coords[:, 1].max()


def legacy_trackset(waper: Waper) -> TrackSet:
    """Tracks of a finished ``Waper`` run: the paths of its pruned tracking graph.

    Centres are the energy-weighted centroids the tracker itself uses. The extent is that of the
    graph nodes in the path. The legacy tracker states no merges or splits, so there are none.
    """
    times = pd.to_datetime(waper.data_array[waper._config.time_label].values)
    rows = []
    for track, path in enumerate(get_track_paths(waper._pruned_tracking_graph)):
        for step, feature in path:
            data = waper._time_step_data[step]
            nodes, info = next(
                (p, i) for p, i in data.rwp_info.items() if i["rwp_id"] == feature
            )
            peak = max(abs(data.pruned_graph.nodes[n]["scalar"]) for n in nodes)
            rows.append((track, times[step], info["weighted_longitude"],
                         info["weighted_latitude"], peak, *_extent(nodes, data.pruned_graph)))
    steps = pd.DataFrame(rows, columns=STEP_COLUMNS + EXTENT_COLUMNS)
    # a repeated timestep in the input gives a track two entries at one time
    return TrackSet(steps.drop_duplicates(["track_id", "time"]))


def graph_nodes(waper: Waper) -> pd.DataFrame:
    """Nodes of the pruned association graphs with the tilt of their edges, for ``tilt_bias``.

    ``azimuth`` is the mean angle (0-90°) between a node's edges and the zonal direction.
    """
    times = pd.to_datetime(waper.data_array[waper._config.time_label].values)
    rows = []
    for time, data in zip(times, waper._time_step_data, strict=True):
        graph = data.pruned_graph
        for node in graph.nodes:
            lon, lat = graph.nodes[node]["coords"]
            angles = []
            for other in graph.neighbors(node):
                x, y = graph.nodes[other]["coords"]
                east = float(wrap180(x - lon)) * np.cos(np.deg2rad(0.5 * (lat + y)))
                angles.append(np.rad2deg(np.arctan2(abs(y - lat), abs(east))))
            if angles:
                rows.append((time, lon % 360.0, lat, graph.nodes[node]["scalar"],
                             float(np.mean(angles))))
    return pd.DataFrame(rows, columns=["time", "lon", "lat", "scalar", "azimuth"])


@dataclass(frozen=True)
class LegacyTracker:
    """``Waper.identify_rwps`` and ``Waper.track_rwps`` behind the benchmark's interface."""

    waper_config: WaperConfig = field(default_factory=default_config)
    name: str = "legacy"

    def config(self) -> dict[str, Any]:
        """The full ``WaperConfig``."""
        return dataclasses.asdict(self.waper_config)

    def scaled(self, factor: float) -> LegacyTracker:
        """Every threshold in m/s times ``factor``; edge weights are m/s per km, so they too."""
        c = self.waper_config
        return dataclasses.replace(self, waper_config=dataclasses.replace(
            c, clip_value=c.clip_value * factor, extrema_threshold=c.extrema_threshold * factor,
            node_pruning_threshold=c.node_pruning_threshold * factor,
            edge_pruning_threshold=c.edge_pruning_threshold * factor,
            max_edge_weight=c.max_edge_weight * factor,
        ))

    def mirrored(self) -> LegacyTracker:
        """The configuration for the other hemisphere."""
        c = self.waper_config
        return dataclasses.replace(self, waper_config=dataclasses.replace(
            c, min_latitude=-c.max_latitude, max_latitude=-c.min_latitude,
            hemisphere="south" if c.hemisphere == "north" else "north",
        ))

    def waper(self, v: xr.DataArray) -> Waper:
        """Run identification and tracking, quietly."""
        waper = Waper.from_config(xr.Dataset({"v": v}), self.waper_config)
        quiet = logging.getLogger("waper")
        level = quiet.level
        quiet.setLevel(logging.ERROR)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                waper.identify_rwps()
                waper.track_rwps()
        finally:
            quiet.setLevel(level)
        return waper

    def run(self, v: xr.DataArray) -> TrackSet:
        """Track ``v`` (time, latitude, longitude)."""
        return legacy_trackset(self.waper(v))
