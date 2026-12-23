"""The tilt-bias monitor must see an envelope that is too low for tilted edges."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from waper.evaluation.tilt import tilt_bias


def _case(ratio_of_azimuth):
    rng = np.random.default_rng(0)
    n = 400
    nodes = pd.DataFrame({"time": np.datetime64("2000-01-01", "ns"),
                          "lon": rng.uniform(0, 359, n), "lat": rng.uniform(25, 75, n),
                          "azimuth": rng.uniform(0, 90, n)})
    amp = xr.DataArray(np.full((1, 91, 360), 20.0), dims=["time", "latitude", "longitude"],
                       coords={"time": [np.datetime64("2000-01-01", "ns")],
                               "latitude": np.arange(90, -1, -1.0), "longitude": np.arange(360.0)})
    nodes["scalar"] = 20.0 / ratio_of_azimuth(nodes.azimuth.values)
    return nodes, amp


def test_flat_when_unbiased():
    out = tilt_bias(*_case(lambda a: np.full(a.shape, 0.8)))
    assert out["bins"].median_ratio.values == pytest.approx(0.8)
    assert out["share_below_half"] == 0.0


def test_falls_when_tilted_nodes_are_underestimated():
    out = tilt_bias(*_case(lambda a: 1.0 - a / 100))
    assert np.all(np.diff(out["bins"].median_ratio) < 0)
    assert 0.3 < out["share_below_half"] < 0.6
