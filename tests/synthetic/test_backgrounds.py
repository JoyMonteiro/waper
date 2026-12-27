"""Tier B: each background has the statistics it claims."""
import numpy as np
import pytest

from waper.synthetic.backgrounds import phase_randomised, planetary_waves, red_noise, vortex

HOURS = np.arange(0, 24 * 60, 6.0)
LAT, LON = np.arange(88.75, 0, -2.5), np.arange(0, 360, 2.5)


def test_red_noise_has_the_stated_rms_memory_and_a_red_spectrum():
    v = red_noise(HOURS, LAT, LON, rms=5.0, memory_hours=36.0, seed=1)
    assert v.std() == pytest.approx(5.0, rel=0.1)
    lag = np.corrcoef(v[1:].ravel(), v[:-1].ravel())[0, 1]
    assert lag == pytest.approx(np.exp(-6 / 36), abs=0.05)
    power = (np.abs(np.fft.rfft(v, axis=2)) ** 2).mean(axis=(0, 1))
    assert power[4:6].mean() > 3 * power[10:13].mean()
    # synoptic waves must not drown in wavenumbers 1-2, or a packet tracker is never tempted
    assert power[4:8].sum() > power[1:3].sum()


def test_red_noise_is_deterministic_for_a_seed():
    a = red_noise(HOURS[:8], LAT, LON, seed=3)
    np.testing.assert_array_equal(a, red_noise(HOURS[:8], LAT, LON, seed=3))
    assert not np.allclose(a, red_noise(HOURS[:8], LAT, LON, seed=4))


def test_red_noise_is_the_same_field_on_a_finer_grid():
    a = red_noise(HOURS[:4], LAT, LON, seed=3)
    b = red_noise(HOURS[:4], LAT, np.arange(0, 360, 1.25), seed=3)
    np.testing.assert_allclose(b[:, :, ::2], a, atol=1e-4)


def test_red_noise_takes_a_spectrum_and_a_memory_for_each_wavenumber():
    spectrum, memory = (3.0, 0.0, 1.0), (240.0, 36.0, 12.0)
    v = red_noise(np.arange(0, 24 * 400, 6.0), LAT[::6], LON, rms=4.0, spectrum=spectrum,
                  memory_hours=memory, seed=2)
    c = np.fft.rfft(v, axis=2)
    power = (np.abs(c) ** 2).mean(axis=(0, 1))
    assert v.std() == pytest.approx(4.0, rel=0.15)
    assert power[1] / power[3] == pytest.approx(3.0, rel=0.3)
    assert power[2] < 1e-6 * power[1] and power[4:].max() < 1e-6 * power[1]
    for k in (1, 3):
        lag = (c[1:, :, k] * c[:-1, :, k].conj()).mean().real / power[k]
        assert lag == pytest.approx(np.exp(-6 / memory[k - 1]), abs=0.05)


def test_red_noise_needs_one_memory_for_each_wavenumber():
    with pytest.raises(ValueError, match="memory"):
        red_noise(HOURS[:4], LAT, LON, spectrum=(1.0, 1.0), memory_hours=(1.0, 2.0, 3.0))


def test_planetary_waves_do_not_move():
    v = planetary_waves(HOURS[:5], LAT, LON, amplitudes=(8, 6, 5))
    np.testing.assert_array_equal(v[0], v[-1])
    power = np.abs(np.fft.rfft(v[0], axis=1)).mean(axis=0)
    assert power[1:4].min() > 1e3 * power[4:].max()


def test_surrogate_keeps_the_power_and_scrambles_the_field():
    rng = np.random.default_rng(0)
    v = np.cumsum(rng.normal(size=(20, 10, 48)), axis=2)
    v -= v.mean(axis=2, keepdims=True)
    s = phase_randomised(v, seed=2)
    assert np.isrealobj(s)
    np.testing.assert_allclose(np.abs(np.fft.fft2(s, axes=(0, 2))),
                               np.abs(np.fft.fft2(v, axes=(0, 2))), atol=1e-6)
    assert abs(np.corrcoef(s.ravel(), v.ravel())[0, 1]) < 0.4
    # the same phase shift at every latitude keeps rows coherent with each other
    row = np.corrcoef(v[:, 0].ravel(), v[:, 1].ravel())[0, 1]
    assert np.corrcoef(s[:, 0].ravel(), s[:, 1].ravel())[0, 1] == pytest.approx(row, abs=1e-6)


def test_vortex_is_an_antisymmetric_pair_with_the_stated_peak():
    v = vortex(np.array([0.0]), np.arange(90, 0, -0.5), np.arange(0, 360, 0.5),
               lon0=180, lat0=45, amplitude=30, radius_km=600)[0]
    assert v.max() == pytest.approx(30, rel=0.02) and v.min() == pytest.approx(-30, rel=0.02)
    _, i = np.unravel_index(v.argmax(), v.shape)
    assert i * 0.5 > 180  # cyclonic: southerly wind to the east
