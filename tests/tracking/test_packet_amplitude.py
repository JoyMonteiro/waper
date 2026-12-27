"""Amplitude fields on packets whose true envelope is known."""
import numpy as np
import pytest
import xarray as xr

from waper.tracking.packets.amplitude import (
    Monogenic,
    ZiminZonal,
    has_shtns,
    make_field,
    smooth,
    t21_truncate,
    temporal_running_mean,
)

needs_shtns = pytest.mark.skipif(not has_shtns(), reason="SHTns not installed")
PEAK = 30.0


def tilted_packet(tilt, lon0=180.0, lat0=45.0, res=1.0, south=False, half_cell=True):
    """A packet whose axis is rotated by ``tilt`` degrees; wavelength 30° of arc, peak 30."""
    first = 90 - res / 2 if half_cell else 90
    lat = np.arange(first, -1e-9 if not half_cell else 0, -res)
    lon = np.arange(0, 360, res)
    y, x = np.meshgrid(lat, lon, indexing="ij")
    dx = ((x - lon0 + 180) % 360 - 180) * np.cos(np.deg2rad(lat0))
    dy, a = y - lat0, np.deg2rad(tilt)
    along, across = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    envelope = PEAK * np.exp(-(along**2) / (2 * 18**2) - across**2 / (2 * 7**2))
    v = envelope * np.cos(2 * np.pi / 30 * along)
    return xr.DataArray(v[None], dims=("time", "latitude", "longitude"), coords={
        "time": [np.datetime64("2000-01-01", "ns")], "latitude": -lat if south else lat,
        "longitude": lon})


def band(e):
    return e.where((abs(e.latitude) > 5) & (abs(e.latitude) < 85), drop=True)


@needs_shtns
@pytest.mark.parametrize("tilt", [0, 15, 30, 45, 60])
def test_monogenic_recovers_the_peak_at_any_axis_tilt(tilt):
    e = band(Monogenic().compute(tilted_packet(tilt)))
    assert float(e.max()) == pytest.approx(PEAK, rel=0.05)


def test_zonal_envelope_loses_a_tilted_packet():
    assert float(band(ZiminZonal().compute(tilted_packet(0))).max()) > 0.88 * PEAK
    assert float(band(ZiminZonal().compute(tilted_packet(60))).max()) < 0.75 * PEAK


@needs_shtns
@pytest.mark.parametrize("res,half_cell", [(2.5, True), (2.5, False), (1.0, False)])
def test_grids_with_and_without_a_row_at_the_pole_agree(res, half_cell):
    e = band(Monogenic().compute(tilted_packet(30, res=res, half_cell=half_cell)))
    assert float(e.max()) == pytest.approx(PEAK, rel=0.05)
    peak = e.where(e == e.max(), drop=True)
    assert abs(float(peak.latitude[0]) - 45) <= res + 1.5


@needs_shtns
@pytest.mark.parametrize("field", [Monogenic(), ZiminZonal()])
def test_southern_hemisphere_is_the_mirror_image(field):
    north = smooth(field.compute(tilted_packet(30)))
    south = smooth(field.compute(tilted_packet(30, south=True)))
    np.testing.assert_allclose(south.values, north.values, atol=1e-6)


@needs_shtns
def test_rotation_in_longitude_rotates_the_field():
    v = tilted_packet(20, res=2.5)
    rolled = v.copy(data=np.roll(v.values, 53, axis=2))
    a, b = (smooth(Monogenic().compute(x)).values for x in (v, rolled))
    np.testing.assert_allclose(np.roll(a, 53, axis=2), b, atol=1e-6)


@needs_shtns
def test_a_global_field_is_not_reflected():
    north = tilted_packet(0)
    both = xr.concat([north, tilted_packet(0, lon0=60.0, south=True).sortby(
        "latitude", ascending=False)], dim="latitude")
    e = Monogenic().compute(both)
    for lat, lon in ((45, 180), (-45, 60)):
        assert float(e.sel(latitude=lat, longitude=lon, method="nearest")[0]) > 0.93 * PEAK
        assert float(e.sel(latitude=-lat, longitude=lon, method="nearest")[0]) < 0.1 * PEAK


@needs_shtns
def test_orientation_is_the_tilt_of_the_wavevector():
    o = Monogenic().orientation(tilted_packet(30))
    e = Monogenic().compute(tilted_packet(30))
    core = o.values[e.values > 0.9 * PEAK]
    # the gradient of the quadrature field vanishes where the crest is, so take the median
    assert np.median(core) == pytest.approx(30, abs=6)


@needs_shtns
def test_a_regional_field_is_refused():
    with pytest.raises(ValueError, match="from the equator to the pole"):
        Monogenic().compute(tilted_packet(0).sel(latitude=slice(80, 20)))
    with pytest.raises(ValueError, match="around the globe"):
        Monogenic().compute(tilted_packet(0).sel(longitude=slice(0, 200)))


@needs_shtns
def test_t21_truncation_agrees_with_spharm():
    spharm = pytest.importorskip("spharm", exc_type=ImportError)
    rng = np.random.default_rng(0)
    half = rng.normal(size=(45, 180)).cumsum(axis=0)
    sht = spharm.Spharmt(180, 90, gridtype="regular")
    globe = np.concatenate([half[::-1], half])
    expected = sht.spectogrd(sht.grdtospec(globe, ntrunc=21))[:45][::-1]
    np.testing.assert_allclose(t21_truncate(half), expected, atol=1e-3 * np.abs(expected).max())


@needs_shtns
def test_t21_removes_small_scales():
    v = tilted_packet(0)
    noisy = v.copy(data=np.cos(np.deg2rad(v.longitude.values * 60)) * np.ones_like(v.values))
    assert np.abs(smooth(noisy, hours=0).sel(latitude=slice(75, 20)).values).max() < 0.05


def test_gaussian_smoothing_has_a_constant_width_in_km():
    lat, lon = np.arange(88.75, 0, -2.5), np.arange(0, 360, 2.5)
    e = xr.DataArray(np.zeros((1, lat.size, lon.size)), dims=("time", "latitude", "longitude"),
                     coords={"time": [np.datetime64("2000-01-01", "ns")], "latitude": lat,
                             "longitude": lon})
    widths = []
    for row in (12, 24):  # 58.75°N, 28.75°N
        one = e.copy(deep=True)
        one[0, row, 72] = 1.0
        s = smooth(one, "gaussian", hours=0)[0, row].values
        d = (lon - 180) * 111.195 * np.cos(np.deg2rad(lat[row]))
        widths.append(np.sqrt((s * d**2).sum() / s.sum()))
    np.testing.assert_allclose(widths, 800, rtol=0.05)


@pytest.mark.parametrize("dt", [1, 3, 6])
def test_running_mean_does_not_displace_a_moving_bump(dt):
    t = np.arange(0, 97, dt)
    x = np.arange(0, 200.0)
    stack = np.exp(-(((x[None] - 40 - t[:, None]) / 8) ** 2))
    out = temporal_running_mean(stack, 24, np.datetime64("2000-01-01") + t * np.timedelta64(1, "h"))
    centre = (out * x).sum(axis=1) / out.sum(axis=1)
    np.testing.assert_allclose(centre, 40 + t, atol=1e-6)
    np.testing.assert_allclose(out[0], stack[0])


def test_running_mean_stays_centred_when_a_step_is_missing():
    t = np.delete(np.arange(0, 60, 6), 5)
    times = np.datetime64("2000-01-01") + t * np.timedelta64(1, "h")
    np.testing.assert_allclose(temporal_running_mean(t[:, None].astype(float), 24, times)[:, 0], t)


def test_make_field_names():
    assert make_field("monogenic", total_wavenumbers=[4, 20]) == Monogenic((4, 20))
    assert make_field("zimin_zonal") == ZiminZonal()
    with pytest.raises(ValueError, match="unknown amplitude field"):
        make_field("peak")
    with pytest.raises(ValueError, match="spatial smoothing"):
        smooth(tilted_packet(0), "box")
