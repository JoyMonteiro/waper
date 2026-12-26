"""Tests for ``waper.io.fields.load_v``: one loader for every ``v`` file on disk."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from waper.io.fields import load_v


def _era5_like(path, *, time_name="valid_time", level=True, lon_start=0.0, lat_hi=90.0,
               lat_lo=-90.0, step=0.25, times=None):
    """Write a small file laid out like the ERA5 downloads, v = latitude + longitude / 1000."""
    lat = np.arange(lat_hi, lat_lo - step / 2, -step)
    lon = lon_start + np.arange(0.0, 360.0, step * 8)  # coarse in longitude to stay small
    if times is None:
        times = pd.date_range("2024-01-01", periods=3, freq="h")
    data = np.broadcast_to(lat[None, :, None] + lon[None, None, :] / 1000.0,
                           (len(times), lat.size, lon.size)).astype("float32")
    dims = (time_name, "latitude", "longitude")
    coords = {time_name: times, "latitude": lat, "longitude": lon}
    if level:
        data = data[:, None]
        dims = (time_name, "pressure_level", "latitude", "longitude")
        coords["pressure_level"] = [300.0]
    ds = xr.Dataset({"v": (dims, data)}, coords=coords)
    ds = ds.assign_coords(number=0)
    ds.to_netcdf(path)
    return path


def test_normalises_dims_and_squeezes_level(tmp_path):
    da = load_v(_era5_like(tmp_path / "a.nc"), hemisphere="both", coarsen=None)
    assert da.dims == ("time", "latitude", "longitude")
    assert "pressure_level" not in da.coords
    assert "number" not in da.coords


def test_accepts_plain_time_name_without_level(tmp_path):
    da = load_v(_era5_like(tmp_path / "a.nc", time_name="time", level=False),
                hemisphere="both", coarsen=None)
    assert da.dims == ("time", "latitude", "longitude")


def test_longitude_wrapped_to_0_360_and_sorted(tmp_path):
    da = load_v(_era5_like(tmp_path / "a.nc", lon_start=-180.0), hemisphere="both", coarsen=None)
    lon = da.longitude.values
    assert lon.min() >= 0 and lon.max() < 360
    assert np.all(np.diff(lon) > 0)


@pytest.mark.parametrize("hemisphere, sign", [("north", 1), ("south", -1)])
def test_hemisphere_slice(tmp_path, hemisphere, sign):
    da = load_v(_era5_like(tmp_path / "a.nc"), hemisphere=hemisphere, coarsen=None)
    lat = da.latitude.values
    assert np.all(sign * lat >= 0)
    assert np.isclose(abs(lat).max(), 90.0) and np.isclose(abs(lat).min(), 0.0)


def test_latitude_descending(tmp_path):
    for hemisphere in ("north", "south", "both"):
        da = load_v(_era5_like(tmp_path / f"{hemisphere}.nc"), hemisphere=hemisphere, coarsen=None)
        assert np.all(np.diff(da.latitude.values) < 0)


def test_coarsen_is_block_mean_counted_from_the_north_pole(tmp_path):
    path = _era5_like(tmp_path / "a.nc")
    nh = load_v(path, hemisphere="north", coarsen=4)
    sh = load_v(path, hemisphere="south", coarsen=4)
    both = load_v(path, hemisphere="both", coarsen=4)
    # the grid of the 1-degree ERA5 files: 89.625 ... -89.375, South Pole row trimmed
    assert both.latitude.size == 180
    np.testing.assert_allclose(both.latitude.values[[0, -1]], [89.625, -89.375])
    # each hemisphere is exactly its rows of the global grid, so validation.nc joins that record
    np.testing.assert_allclose(nh.latitude.values[[0, -1]], [89.625, 0.625])
    np.testing.assert_allclose(sh.latitude.values[[0, -1]], [-0.375, -89.375])
    np.testing.assert_allclose(nh.values, both.sel(latitude=nh.latitude).values)
    np.testing.assert_allclose(sh.values, both.sel(latitude=sh.latitude).values)
    # v = lat + lon/1000 is linear, so the block mean equals the value at the block centre
    np.testing.assert_allclose(nh.isel(time=0).values[:, 0],
                               nh.latitude.values + nh.longitude.values[0] / 1000, atol=1e-5)


def test_time_window(tmp_path):
    times = pd.date_range("2024-01-01", periods=48, freq="h")
    da = load_v(_era5_like(tmp_path / "a.nc", times=times), hemisphere="north", coarsen=None,
                start="2024-01-01T06", end="2024-01-01T11")
    assert da.sizes["time"] == 6
    assert str(da.time.values[0])[:13] == "2024-01-01T06"


def test_rejects_unknown_hemisphere(tmp_path):
    with pytest.raises(ValueError, match="hemisphere"):
        load_v(_era5_like(tmp_path / "a.nc"), hemisphere="east")


def test_hemisphere_file_cannot_serve_the_other(tmp_path):
    path = _era5_like(tmp_path / "a.nc", lat_lo=0.0)
    with pytest.raises(ValueError, match="no latitudes"):
        load_v(path, hemisphere="south", coarsen=None)


def test_coarsened_north_never_mixes_in_southern_rows(tmp_path):
    path = _era5_like(tmp_path / "a.nc", times=pd.date_range("2024-01-01", periods=50, freq="h"))
    ds = xr.open_dataset(path).load()
    ds["v"] = ds["v"].where(ds.latitude >= 0)  # southern rows NaN
    ds.to_netcdf(tmp_path / "b.nc")
    nh = load_v(tmp_path / "b.nc", hemisphere="north", coarsen=4, chunk_hours=7)
    assert nh.sizes["time"] == 50
    assert not np.isnan(nh.values).any()
