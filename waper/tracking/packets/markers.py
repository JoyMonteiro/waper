"""Packet markers: the persistent maxima of an amplitude field, and their basins (plan §4.2, C2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

#: Basin label of a pixel that belongs to no marker.
NO_BASIN = -1


@dataclass(frozen=True)
class Markers:
    """The maxima of one timestep whose persistence reaches the lower threshold.

    Attributes:
        lon, lat: Positions in degrees.
        value: Amplitude at each maximum.
        persistence: Height of each maximum above the saddle that joins it to a higher one.
        parent: Index of the marker on the other side of that saddle, or -1.
        basin: For each pixel (latitude, longitude) the index of its marker, or -1. A pixel
            belongs to the marker it climbs to.
    """

    lon: np.ndarray
    lat: np.ndarray
    value: np.ndarray
    persistence: np.ndarray
    parent: np.ndarray
    basin: np.ndarray

    def __len__(self) -> int:
        return self.lon.size

    def owners(self, names: np.ndarray, nobody: int = 0) -> np.ndarray:
        """Basin map in terms of ``names``, one integer per marker.

        The basin of a marker named ``nobody`` goes to its parent, or on to the parent's parent.
        """
        resolved = np.append(np.asarray(names, dtype=np.int64), nobody)  # last entry: no basin
        for i in range(len(self)):
            j = i
            while j >= 0 and names[j] == nobody:
                j = int(self.parent[j])
            resolved[i] = nobody if j < 0 else names[j]
        return resolved[self.basin]


def find_markers(amplitude: np.ndarray, lat: np.ndarray, lon: np.ndarray, *, persistence: float,
                 floor: float, lat_min: float = 20.0, lat_max: float = 75.0) -> Markers:
    """Maxima with at least this persistence and value, by union-find over descending amplitude.

    Args:
        amplitude: Field (latitude, longitude), periodic in longitude.
        lat, lon: Its coordinates in degrees; one hemisphere.
        persistence: Least height above the saddle to a higher maximum, or above the lowest
            value in the field for the highest one. Heights are not followed below
            ``floor - persistence``, so a large one is a lower limit.
        floor: Least amplitude of a marker, and of a pixel that belongs to a basin.
        lat_min, lat_max: Distance from the equator, in degrees, of the rows that are used.

    A maximum on the first or last of those rows counts only if it is one of the whole field too:
    the cut itself makes ridges into maxima.
    """
    inside = np.nonzero((np.abs(lat) >= lat_min) & (np.abs(lat) <= lat_max))[0]
    ny, nx = amplitude.shape
    basin = np.full((ny, nx), NO_BASIN, dtype=np.int64)
    none = np.empty(0)
    if inside.size == 0:
        return Markers(none, none, none, none, none.astype(int), basin)
    first, last = int(inside[0]), int(inside[-1])
    flat = np.asarray(amplitude, dtype=float).ravel()
    # the highest maximum of all rises from the lowest value there is
    lowest = max(floor - persistence, float(flat[first * nx:(last + 1) * nx].min()))
    order = np.arange(first * nx, (last + 1) * nx)
    order = order[flat[order] >= lowest]
    order = order[np.argsort(-flat[order], kind="stable")]

    peak_of: dict[int, int] = {}  # pixel -> maximum it climbs to
    root: dict[int, int] = {}  # maximum -> maximum, up to the highest of its component
    saddle: dict[int, tuple[float, int]] = {}  # maximum -> amplitude and peak across its saddle

    def find(a: int) -> int:
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for p in order.tolist():
        row, col = divmod(p, nx)
        around = [p - col + (col + 1) % nx, p - col + (col - 1) % nx]
        if row > first:
            around.append(p - nx)
        if row < last:
            around.append(p + nx)
        seen = [q for q in around if q in peak_of]
        if not seen:
            peak_of[p] = p
            root[p] = p
            continue
        up = max(seen, key=lambda q: flat[q])
        peak_of[p] = peak_of[up]
        for q in seen:
            a, b = find(peak_of[p]), find(peak_of[q])
            if a == b:
                continue
            # the lower maximum ends here; what lies across the saddle is the other side's peak
            low, high, across = (a, b, peak_of[q]) if (flat[a], -a) < (flat[b], -b) else (
                b, a, peak_of[p])
            saddle[low] = (float(flat[p]), across)
            root[low] = high

    if not root:
        return Markers(none, none, none, none, none.astype(int), basin)
    true_peak = np.asarray(amplitude) >= maximum_filter(amplitude, size=3, mode=("nearest", "wrap"))
    height = {m: float(flat[m]) - saddle.get(m, (lowest, -1))[0] for m in root}
    kept = sorted((m for m in root if height[m] >= persistence and flat[m] >= floor
                   and true_peak.flat[m]), key=lambda m: -flat[m])
    index = {m: i for i, m in enumerate(kept)}

    def owner(m: int) -> int:
        while m not in index:
            if m not in saddle:
                return NO_BASIN
            m = saddle[m][1]
        return index[m]

    resolved = {m: owner(m) for m in root}
    for p, m in peak_of.items():
        if flat[p] >= floor:
            basin.flat[p] = resolved[m]
    at = np.array(kept, dtype=int)
    return Markers(
        lon=np.asarray(lon, float)[at % nx], lat=np.asarray(lat, float)[at // nx],
        value=flat[at], persistence=np.array([height[m] for m in kept]),
        parent=np.array([resolved[saddle[m][1]] if m in saddle else NO_BASIN for m in kept],
                        dtype=int),
        basin=basin,
    )
