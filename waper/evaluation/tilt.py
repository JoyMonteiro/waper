"""Tilt-bias monitor (plan §3.6): does the amplitude field underestimate packets that lean?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

#: Edges of the azimuth bins: angle of a node's graph edges from the zonal direction.
AZIMUTH_BINS = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)


def tilt_bias(nodes: pd.DataFrame, amplitude: xr.DataArray) -> dict[str, Any]:
    """Compare an amplitude field with ``|v|`` at graph nodes, by the tilt of their edges.

    Args:
        nodes: ``time, lon, lat, scalar, azimuth``, one row per graph node with an edge.
            ``azimuth`` is the angle between the edges and the zonal direction (0-90°).
        amplitude: The amplitude field (time, latitude, longitude), in the units of ``scalar``.

    Returns:
        ``bins``: node count and median ratio E/|v| per azimuth bin; flat means unbiased.
        ``share_below_half``: share of nodes with E below half of |v|.
    """
    at = amplitude.sel(
        time=xr.DataArray(nodes.time.to_numpy(), dims="node"),
        latitude=xr.DataArray(nodes.lat.to_numpy(float), dims="node"),
        longitude=xr.DataArray(nodes.lon.to_numpy(float) % 360.0, dims="node"),
        method="nearest",
    ).to_numpy()
    ratio = pd.Series(at / np.abs(nodes.scalar.to_numpy(float)))
    label = pd.cut(nodes.azimuth.to_numpy(float), AZIMUTH_BINS, include_lowest=True)
    bins = ratio.groupby(label, observed=False).agg(n="size", median_ratio="median")
    return {"bins": bins, "share_below_half": float((ratio < 0.5).mean())}
