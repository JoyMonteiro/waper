"""Tier D: group velocity and spreading must emerge from the dispersion relation."""
import numpy as np
import pytest
from scipy.signal import hilbert

from waper.synthetic.dispersive import DispersivePacket
from waper.synthetic.packets import deg_per_hour, wrap180
from waper.synthetic.scene import Grid, compose

H = np.arange(0, 121, 6.0)


def _packet(**kw):
    args = {"packet_id": 1, "lon0": 90.0, "lat0": 50.0, "amplitude": 35.0, "wavenumber": 6.0,
            "bandwidth": 1.5, "mean_flow": 15.0, "meridional_wavenumber": 2.0}
    args.update(kw)
    return DispersivePacket(**args)


def test_exact_envelope_peaks_where_the_hilbert_envelope_of_the_field_peaks():
    p = _packet()
    lon = np.arange(0, 360, 1.0)
    v = p.render(H, np.array([50.0]), lon)[:, 0]
    numeric = lon[np.abs(hilbert(v, axis=1)).argmax(axis=1)]
    assert np.abs(wrap180(numeric - p.track(H).lon)).max() <= 1.5


def test_emergent_group_speed_matches_the_derivative_of_the_dispersion_relation():
    p = _packet()
    slope = np.polyfit(H, p.track(H).lon, 1)[0]
    assert slope / deg_per_hour(1.0, 50.0) == pytest.approx(p.group_speed(), rel=0.05)
    assert p.group_speed() > p.phase_speed() > 0


SPREADING = {"bandwidth": 2.5, "wavenumber": 7.0, "meridional_wavenumber": 1.0, "mean_flow": 12.0}


def test_amplitude_peaks_at_focus_and_width_grows_away_from_it():
    p = _packet(**SPREADING)
    t = p.track(np.arange(0, 241, 24.0))
    assert t.amplitude[0] == pytest.approx(35.0, rel=1e-3)
    assert np.all(np.diff(t.amplitude) < 0)
    assert t.half_width[-1] > 1.6 * t.half_width[0]


def test_focusing_is_the_mirror_image_of_spreading():
    out = _packet(**SPREADING).track(H)
    into = _packet(focus_hour=120.0, **SPREADING).track(H)
    np.testing.assert_allclose(into.amplitude, out.amplitude[::-1], rtol=1e-3)
    assert into.lon[-1] > into.lon[0]  # still travels east


def test_lineages_sit_on_the_extrema_and_keep_their_number():
    scene = compose("d", [_packet()], Grid(days=5, res=0.5))
    rows = scene.truth.lineages
    rows = rows[rows.signed_amplitude.abs() > 15]
    lat = float(scene.v.latitude.sel(latitude=50, method="nearest"))
    at = scene.v.sel(latitude=lat)
    read = np.array([float(at.sel(time=r.time).interp(longitude=min(r.lon, 359.5)))
                     for r in rows.itertuples()])
    np.testing.assert_allclose(read, rows.signed_amplitude, atol=0.6)
    for _, g in rows.groupby("lineage_id"):
        step = wrap180(np.diff(g.lon.values)) / 6 / deg_per_hour(1.0, 50.0)
        assert np.all(np.abs(step - _packet().phase_speed()) < 5.0)


def test_extra_decay_multiplies_the_amplitude():
    plain, lossy = _packet().track(H), _packet(decay_hours=240.0).track(H)
    np.testing.assert_allclose(lossy.amplitude, plain.amplitude * np.exp(-H / 240.0), rtol=1e-6)
