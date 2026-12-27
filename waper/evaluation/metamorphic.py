"""Metamorphic properties: changes to the input that must not change the tracks (plan §5.3, L2).

Each property runs the tracker on a field and on a transformed copy, undoes the transformation on
the second set of tracks, and reports how well the two agree as an IDF1 that treats the first run
as the truth. No property needs to know what is really in the field.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import pandas as pd
import xarray as xr

from waper.synthetic.truth import EVENT_COLUMNS, LINEAGE_COLUMNS, Truth

from .metrics import score
from .trackset import TrackSet

#: Two centres this close in longitude (and 15° in latitude) are the same packet in both runs.
AGREEMENT_HALF_WIDTH_DEG = 15.0


class Tracker(Protocol):
    """Anything that can be benchmarked."""

    @property
    def name(self) -> str:
        """Short name for scorecards."""
        ...

    def config(self) -> dict[str, Any]:
        """Every setting, for the scorecard."""
        ...

    def run(self, v: xr.DataArray) -> TrackSet:
        """Track ``v`` (time, latitude, longitude)."""
        ...

    def scaled(self, factor: float) -> Tracker:
        """The same tracker with every amplitude threshold multiplied by ``factor``."""
        ...

    def mirrored(self) -> Tracker:
        """The same tracker for the other hemisphere."""
        ...


def agreement(first: TrackSet, second: TrackSet) -> float:
    """IDF1 of ``second`` with ``first`` as the truth; 1 if both are empty."""
    a = first.steps
    if a.empty or second.steps.empty:
        return 1.0 if a.empty and second.steps.empty else 0.0
    packets = pd.DataFrame({
        "packet_id": a.track_id, "time": a.time, "lon_c": a.lon, "lat_c": a.lat,
        "half_width_deg": AGREEMENT_HALF_WIDTH_DEG, "lat_half_deg": 0.0,
        "amplitude": a.amplitude, "detectable": True, "dont_care": False,
    })
    truth = Truth(packets, pd.DataFrame(columns=LINEAGE_COLUMNS), pd.DataFrame(columns=EVENT_COLUMNS))
    return float(score(truth, second)["idf1"])


def _at_times(tracks: TrackSet, times: np.ndarray) -> TrackSet:
    return tracks.with_steps(tracks.steps[tracks.steps.time.isin(pd.to_datetime(times))])


def _noise(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    noise = np.random.default_rng(0).normal(scale=1.0, size=v.shape).astype(v.dtype)
    return {"sigma_1ms": agreement(base, tracker.run(v + noise))}


def _subsample(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    step = (v.time.values[1] - v.time.values[0]) / np.timedelta64(1, "h")
    out = {}
    for hours in (3, 6, 12):
        every = round(hours / step)
        if every < 2 or abs(every * step - hours) > 1e-6 or hours > 6 * max(step, 1):
            continue
        thin = v.isel(time=slice(None, None, every))
        out[f"every_{hours}h"] = agreement(_at_times(base, thin.time.values), tracker.run(thin))
    return out


def _coarsen(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    coarse = v.coarsen(latitude=2, longitude=2, boundary="trim").mean()  # type: ignore[attr-defined, unused-ignore]
    return {"block_2": agreement(base, tracker.run(coarse))}


def _roll(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    out = {}
    n = v.sizes["longitude"]
    for name, cells in (("90deg", n // 4), ("180deg", n // 2)):
        moved = v.copy(data=np.roll(v.values, cells, axis=v.get_axis_num("longitude")))
        tracks = tracker.run(moved)
        back = tracks.steps.assign(lon=(tracks.steps.lon - 360.0 * cells / n) % 360.0)
        out[name] = agreement(base, tracks.with_steps(back))
    return out


def _reverse(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    # the axis is reflected, not just relabelled, so uneven spacing is reversed too
    first, last = v.time.values[0], v.time.values[-1]
    backwards = v.isel(time=slice(None, None, -1)).assign_coords(
        time=first + (last - v.time.values[::-1]))
    tracks = tracker.run(backwards)
    back = tracks.steps.assign(
        time=pd.Timestamp(first) + (pd.Timestamp(last) - tracks.steps.time))
    return {"reversed": agreement(base, tracks.with_steps(back))}


def _window(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    n = v.sizes["time"]
    inner = v.isel(time=slice(n // 4, n - n // 4))
    return {"middle_half": agreement(_at_times(base, inner.time.values), tracker.run(inner))}


def _scale(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    return {f"times_{f:g}": agreement(base, tracker.scaled(f).run(v * f)) for f in (0.5, 2.0)}


def _mirror(tracker: Tracker, v: xr.DataArray, base: TrackSet) -> dict[str, float]:
    flipped = v.assign_coords(latitude=-v.latitude).sortby("latitude", ascending=False)
    tracks = tracker.mirrored().run(flipped)
    return {"equator": agreement(base, tracks.with_steps(tracks.steps.assign(lat=-tracks.steps.lat)))}


_RUNNERS: dict[str, Callable[[Tracker, xr.DataArray, TrackSet], dict[str, float]]] = {
    "M1": _noise, "M2": _subsample, "M3": _coarsen, "M4": _roll,
    "M5": _reverse, "M6": _window, "M7": _scale, "M8": _mirror,
}
PROPERTIES = tuple(_RUNNERS)


def run_property(
    name: str, tracker: Tracker, v: xr.DataArray, base: TrackSet | None = None
) -> dict[str, float]:
    """Agreement (0-1) under each transformation of property ``name`` (M1-M8).

    M1 adds 1 m/s white noise; M2 thins the time axis; M3 averages 2 × 2 blocks; M4 rotates the
    field in longitude; M5 runs time backwards; M6 tracks the middle half only; M7 multiplies the
    field and the thresholds by one factor; M8 reflects the field in the equator.

    Args:
        name: Property.
        tracker: The tracker under test.
        v: Input field.
        base: Tracks of ``v`` itself, if already computed.
    """
    return _RUNNERS[name](tracker, v, tracker.run(v) if base is None else base)
