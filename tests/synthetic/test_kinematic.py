"""Self-tests of the kinematic (Tier K) generator: the truth must describe the field."""
import numpy as np
import pytest

from waper.synthetic.packets import KinematicPacket, deg_per_hour
from waper.synthetic.scene import Grid, compose


def _slope_ms(times, lon, lat):
    hours = (times - times.min()) / np.timedelta64(1, "h")
    slope = np.polyfit(hours, np.rad2deg(np.unwrap(np.deg2rad(lon))), 1)[0]
    return slope / deg_per_hour(1.0, lat)


def _scene(**kw):
    args = {"packet_id": 1, "lon0": 60.0, "lat0": 50.0, "c_g": 25.0, "c_p": 8.0,
            "wavenumber": 7.0, "amplitude": 35.0}
    args.update(kw)
    return compose("t", [KinematicPacket(**args)], Grid(days=6))


def test_field_is_shaped_like_real_input():
    v = _scene().v
    assert v.dims == ("time", "latitude", "longitude")
    assert v.name == "v"
    assert np.all(np.diff(v.latitude) < 0) and np.all(np.diff(v.longitude) > 0)
    assert v.longitude.min() >= 0 and v.longitude.max() < 360
    assert np.issubdtype(v.time.dtype, np.datetime64)
    assert np.isfinite(v.values).all()


@pytest.mark.parametrize("c_g,c_p", [(25, 8), (12, 12), (20, 0), (20, -6), (0, 12)])
def test_truth_centres_and_crests_move_at_the_prescribed_speeds(c_g, c_p):
    truth = _scene(c_g=c_g, c_p=c_p).truth
    p = truth.packets
    assert _slope_ms(p.time.values, p.lon_c.values, 50.0) == pytest.approx(c_g, abs=1e-6)
    longest = truth.lineages.groupby("lineage_id").size().idxmax()
    crest = truth.lineages[truth.lineages.lineage_id == longest]
    assert _slope_ms(crest.time.values, crest.lon.values, 50.0) == pytest.approx(c_p, abs=1e-6)


def test_field_agrees_with_the_truth_lineages():
    """The rendered v, read at every truth crest or trough, is the stated amplitude."""
    scene = compose("t", [KinematicPacket(1, 60, 50, 25, 8, 7, 35)], Grid(days=4, res=0.5))
    rows = scene.truth.lineages
    read = np.array([
        float(scene.v.sel(time=r.time).interp(longitude=r.lon, latitude=r.lat))
        for r in rows.itertuples() if 1 < r.lon < 359
    ])
    said = rows[(rows.lon > 1) & (rows.lon < 359)].signed_amplitude.values
    np.testing.assert_allclose(read, said, atol=0.35)


def test_crests_turn_over_when_group_outruns_phase():
    truth = _scene().truth
    first, last = truth.lineages.time.min(), truth.lineages.time.max()
    strong = truth.lineages[truth.lineages.signed_amplitude.abs() > 10]
    a = set(strong[strong.time == first].lineage_id)
    b = set(strong[strong.time == last].lineage_id)
    assert a and b and a.isdisjoint(b)


def test_half_width_is_where_the_envelope_halves():
    packet = KinematicPacket(1, 180, 50, 0, 0, 6, 30, half_width=30)
    env = packet.envelope(np.array([0.0]), np.array([50.0]), np.array([180.0, 210.0]))
    np.testing.assert_allclose(env[0, 0], [30, 15])


def test_wavenumber_change_keeps_the_crest_at_the_centre_at_phase_speed():
    packet = KinematicPacket(1, 60, 50, 20, 8, lambda t: 5 + 3 * t / 144, 35)
    h = np.arange(0, 144, 1.0)
    theta = packet.phase(h)
    k = 5 + 3 * h / 144
    rate = np.gradient(theta, h)[1:-1] / k[1:-1]
    np.testing.assert_allclose(
        np.rad2deg(rate), deg_per_hour(20 - 8, 50), rtol=1e-3)


def test_trough_ratio_deepens_troughs_only():
    lin = _scene(trough_ratio=1.75).truth.lineages
    assert abs(lin.signed_amplitude.min()) / lin.signed_amplitude.max() == pytest.approx(1.75, rel=0.05)


def test_events_follow_the_detection_level():
    amp = lambda t: 40 * np.clip(np.minimum(t, 144 - t) / 48, 0, 1)  # noqa: E731
    truth = _scene(amplitude=amp).truth
    hours = (truth.events.set_index("kind").time - np.datetime64("2000-01-01")) / np.timedelta64(1, "h")
    # 20 m/s is reached at 24 h and lost at 120 h
    assert hours["genesis"] == pytest.approx(24) and hours["lysis"] == pytest.approx(120)
    p = truth.packets
    assert p[p.amplitude < 20].detectable.sum() == 0
    assert p[(p.amplitude >= 16) & (p.amplitude <= 24)].dont_care.all()


def test_a_packet_present_throughout_has_no_genesis_or_lysis():
    assert len(_scene().truth.events) == 0


def test_rendering_does_not_depend_on_the_sampling():
    p = KinematicPacket(1, 60, 50, 25, 8, 7, 35)
    fine = compose("t", [p], Grid(days=3, dt_hours=1)).v
    coarse = compose("t", [p], Grid(days=3, dt_hours=6)).v
    np.testing.assert_allclose(fine.isel(time=slice(None, None, 6)), coarse, atol=1e-4)


def test_southern_hemisphere_grid_mirrors_the_field():
    p = KinematicPacket(1, 60, 50, 25, 8, 7, 35)
    nh = compose("t", [p], Grid(days=1))
    sh = compose("t", [p], Grid(days=1, hemisphere="south"))
    np.testing.assert_allclose(sh.v.values[:, ::-1], nh.v.values)
    assert (sh.v.latitude < 0).all() and (sh.truth.packets.lat_c < 0).all()
    assert (sh.truth.lineages.lat < 0).all()


def test_validation_rejects_time_running_backwards():
    truth = _scene().truth
    truth.packets = truth.packets.iloc[::-1]
    with pytest.raises(ValueError, match="time"):
        truth.validate()
