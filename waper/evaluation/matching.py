"""Match tracker centres to true packets, one timestep at a time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from waper.synthetic.packets import EARTH_RADIUS_M, wrap180
from waper.synthetic.truth import Truth

from .trackset import TrackSet

#: A tracker centre further than this in latitude from the packet centre does not match it.
#: Packets that are taller than this (scenario S17) use their own half-height.
LAT_GATE_DEG = 15.0
_FORBIDDEN = 1e9


def great_circle_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km between points in degrees, broadcasting."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(np.subtract(lon2, lon1)) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M / 1000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class Matches:
    """Result of matching.

    Attributes:
        pairs: The one-to-one match of each timestep: ``packet_id, track_id, time, scored`` and
            the true and tracked centres.
        gated: Every (packet, track, time) with the track centre inside the packet, before the
            one-to-one restriction. Same columns.
        ignored_steps: Tracker rows (index into ``steps``) that are neither right nor wrong:
            inside a packet that is not scored at that time, and in no scored one.
    """

    pairs: pd.DataFrame
    gated: pd.DataFrame
    ignored_steps: pd.Index


def scored_rows(truth: Truth) -> pd.Series:
    """Truth rows a tracker is expected to find: detectable and not a don't-care step."""
    p = truth.packets
    return p.detectable.astype(bool) & ~p.dont_care.astype(bool)


def match(truth: Truth, tracks: TrackSet) -> Matches:
    """Match by minimum total great-circle distance within each timestep.

    A track centre can match a packet only within its half-width in longitude and 15° (or its
    half-height, if larger) in latitude.
    """
    p = truth.packets.assign(scored=scored_rows(truth))
    s = tracks.steps[["track_id", "time", "lon", "lat"]].reset_index(names="step")
    both = p.merge(s, on="time", how="inner")
    lon_ok = np.abs(wrap180(both.lon - both.lon_c)) <= both.half_width_deg
    lat_ok = (both.lat - both.lat_c).abs() <= np.maximum(LAT_GATE_DEG, both.lat_half_deg)
    gated = both[lon_ok & lat_ok].copy()
    gated["distance_km"] = great_circle_km(gated.lon_c, gated.lat_c, gated.lon, gated.lat)

    keep: list[int] = []
    for _, now in gated.groupby("time", sort=False):
        if len(now) == 1:
            keep.append(now.index[0])
            continue
        cost = now.pivot(index="packet_id", columns="track_id", values="distance_km")
        row_of = now.reset_index().pivot(index="packet_id", columns="track_id", values="index")
        i, j = linear_sum_assignment(cost.fillna(_FORBIDDEN).to_numpy())
        keep += [int(r) for r in row_of.to_numpy()[i, j] if np.isfinite(r)]
    pairs = gated.loc[keep].sort_values(["packet_id", "time"], ignore_index=True)

    in_scored = set(gated.step[gated.scored])
    in_unscored = set(gated.step[~gated.scored])
    matched_scored = set(pairs.step[pairs.scored])
    ignored = (in_unscored - in_scored) | (set(pairs.step[~pairs.scored]) - matched_scored)
    return Matches(pairs, gated, pd.Index(sorted(ignored)))
