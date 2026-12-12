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
) -> xr.DataArray:
    """Return ``v`` as ``(time, latitude, longitude)``, lazily loaded.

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
        (``coarsen(4)``). Blocks are counted from the pole of the selected hemisphere and a
        block that does not fill is trimmed, so one hemisphere loses its equator row and the
        two hemispheres get mirror-image grids (89.625 ... 0.625 and -0.625 ... -89.625).
        With ``"both"`` they are counted from the North Pole and the South Pole row is
        trimmed, as in the 1° ERA5 files (89.625 ... -89.375). ``None`` keeps the native grid.
    variable
        Name of the data variable.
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
    if hemisphere == "north":
        da = da.sel(latitude=slice(90.0, 0.0))
    elif hemisphere == "south":
        da = da.sel(latitude=slice(0.0, -90.0))
    if da.sizes["latitude"] < 2:
        raise ValueError(f"{path}: no latitudes in the {hemisphere} hemisphere beyond the equator")

    if start is not None or end is not None:
        da = da.sortby("time").sel(time=slice(start, end))

    if coarsen:
        if hemisphere == "south":
            da = da.sortby("latitude")  # count blocks from the South Pole
        da = da.coarsen(  # type: ignore[attr-defined]
            latitude=coarsen, longitude=coarsen, boundary="trim"
        ).mean()
        da = da.sortby("latitude", ascending=False)

    da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude")
    return da.transpose("time", "latitude", "longitude")
