"""Load the meridional wind ``v`` from any of the project's files in one normal form.

The files on disk differ in layout: the ERA5 downloads call time ``valid_time`` and carry a
singleton ``pressure_level``; older files call it ``time``; longitudes run either 0..360 or
-180..180. ``load_v`` hides all of that and returns ``v`` with dimensions
``(time, latitude, longitude)``, longitude in [0, 360) ascending and latitude descending.

The hemisphere is selected *before* any values are read, so loading one hemisphere never
touches the other. That matters here: the southern hemisphere of ``validation.nc`` is part of
the sealed holdout (``tracking_reset_plan.md`` §5.4).
"""

from __future__ import annotations

from os import PathLike
from typing import Literal

import numpy as np
import xarray as xr

Hemisphere = Literal["north", "south", "both"]


def load_v(
    path: str | PathLike[str],
    *,
    hemisphere: Hemisphere = "north",
    start: str | None = None,
    end: str | None = None,
    coarsen: int | None = 4,
    variable: str = "v",
    chunk_hours: int = 24,
) -> xr.DataArray:
    """Return ``v`` as ``(time, latitude, longitude)``.

    The hemisphere and time window are selected before anything is read. With
    ``coarsen=None`` the result is lazy; with a block size it is read ``chunk_hours`` steps at
    a time and returned in memory.

    Parameters
    ----------
    path
        NetCDF file holding ``variable``.
    hemisphere
        ``"north"`` keeps latitudes >= 0, ``"south"`` latitudes <= 0, ``"both"`` everything.
    start, end
        Optional inclusive time bounds, anything ``xarray`` can parse.
    coarsen
        Block size for an area mean, the project's convention for going from 0.25° to 1°
        (``coarsen(4)``). Blocks are counted from the North Pole whatever the hemisphere and
        a block that does not fill is trimmed, so the result is the grid of the 1° ERA5 files
        in ``datasets/era5_300hPa/`` (89.625 ... -89.375): ``"north"`` gives
        89.625 ... 0.625 and ``"south"`` -0.375 ... -89.375. ``None`` keeps the native grid.
    variable
        Name of the data variable.
    chunk_hours
        Time steps read at once when coarsening.
    """
    if hemisphere not in ("north", "south", "both"):
        raise ValueError(f"hemisphere must be 'north', 'south' or 'both', not {hemisphere!r}")

    da = xr.open_dataset(path)[variable]
    if "valid_time" in da.dims:
        da = da.rename({"valid_time": "time"})
    for dim in [d for d in da.dims if d not in ("time", "latitude", "longitude")]:
        if da.sizes[dim] != 1:
            raise ValueError(f"dimension {dim!r} has size {da.sizes[dim]}; expected a singleton")
        da = da.squeeze(dim, drop=True)
    da = da.drop_vars([c for c in da.coords if c not in ("time", "latitude", "longitude")])

    da = da.sortby("latitude", ascending=False)
    lat = da.latitude.values
    if hemisphere == "north":
        keep = lat >= 0
    elif hemisphere == "south":
        keep = lat <= 0
        if coarsen and lat[0] > 0:
            # the equator row belongs to the first southern block when blocks are counted
            # from the North Pole; drop the northern rows a whole number of blocks at a time
            n_north = int((lat > 0).sum())
            keep = np.arange(lat.size) >= (n_north // coarsen) * coarsen
    else:
        keep = np.ones(lat.size, dtype=bool)
    if int((lat[keep] != 0).sum()) < 1:
        raise ValueError(f"{path}: no latitudes in the {hemisphere} hemisphere beyond the equator")
    da = da.isel(latitude=np.nonzero(keep)[0])

    if start is not None or end is not None:
        da = da.sortby("time").sel(time=slice(start, end))

    if coarsen:
        # Without dask, coarsening a backend array reads all of it. Read the selection a
        # day at a time instead, so only the requested hemisphere and window are ever read.
        parts = []
        for i in range(0, da.sizes["time"], chunk_hours):
            sub = da.isel(time=slice(i, i + chunk_hours)).load()
            parts.append(sub.coarsen(  # type: ignore[attr-defined, unused-ignore]
                latitude=coarsen, longitude=coarsen, boundary="trim"
            ).mean())
        da = xr.concat(parts, dim="time")
        if hemisphere == "south":
            da = da.isel(latitude=np.nonzero(da.latitude.values < 0)[0])

    da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude")
    return da.transpose("time", "latitude", "longitude")
