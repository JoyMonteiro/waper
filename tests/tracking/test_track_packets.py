"""``Waper.track_packets`` from a field and a configuration."""
import dataclasses
import sys

import numpy as np
import pytest
import xarray as xr

from waper.evaluation.legacy import default_config
from waper.evaluation.packet import PacketTracker, packet_trackset
from waper.interface.api import Waper, WaperConfig
from waper.synthetic.scenarios import build
from waper.tracking.packets import amplitude
from waper.tracking.packets.amplitude import has_shtns

needs_shtns = pytest.mark.skipif(not has_shtns(), reason="SHTns not installed")


def configured(**changes):
    return dataclasses.replace(default_config(), **changes)


def track(v, **changes):
    return Waper.from_config(xr.Dataset({"v": v}), configured(**changes)).track_packets()


@pytest.fixture(scope="module")
def scene():
    return build("S03")  # crests stand still, energy moves east


@needs_shtns
def test_one_packet_is_one_track_that_moves_with_the_energy(scene):
    out = track(scene.v)
    assert out.steps.track_id.nunique() == 1 and len(out.steps) == scene.v.time.size
    lon = np.rad2deg(np.unwrap(np.deg2rad(out.steps.lon)))
    truth = np.rad2deg(np.unwrap(np.deg2rad(scene.truth.packets.lon_c)))
    # 154° of travel; a tracker that follows crests would not move at all
    assert lon[-1] - lon[0] == pytest.approx(truth[-1] - truth[0], rel=0.1)


@needs_shtns
def test_result_is_on_the_grid_of_the_input(scene):
    out = track(scene.v)
    for field in (out.basins, out.amplitude):
        assert field.dims == ("time", "latitude", "longitude") and field.shape == scene.v.shape
    row = out.steps.iloc[5]
    assert int(out.basins.sel(time=row.time, latitude=row.lat, longitude=row.lon)) == row.track_id
    assert float(out.amplitude.sel(time=row.time, latitude=row.lat, longitude=row.lon)
                 ) == pytest.approx(row.amplitude)


def test_zonal_field_with_gaussian_smoothing_needs_no_shtns(scene, monkeypatch):
    monkeypatch.setitem(sys.modules, "shtns", None)
    amplitude._transform.cache_clear()
    out = track(scene.v, amplitude_field="zimin_zonal", spatial_smoothing="gaussian")
    assert out.steps.track_id.nunique() == 1


def test_a_missing_shtns_is_explained(scene, monkeypatch):
    monkeypatch.setitem(sys.modules, "shtns", None)
    amplitude._transform.cache_clear()
    with pytest.raises(ImportError, match="zimin_zonal"):
        track(scene.v)


@needs_shtns
def test_other_names_for_the_coordinates(scene):
    v = scene.v.rename(time="valid_time", latitude="lat", longitude="lon").transpose(
        "lon", "valid_time", "lat")
    out = track(v, time_label="valid_time", latitude_label="lat", longitude_label="lon")
    same = track(scene.v)
    np.testing.assert_allclose(out.steps.lon, same.steps.lon)


@needs_shtns
def test_hemisphere_of_a_global_field(scene):
    flipped = scene.v.assign_coords(latitude=-scene.v.latitude).sortby("latitude", ascending=False)
    both = xr.concat([scene.v * 0, flipped], dim="latitude")
    south = track(both, hemisphere="south", min_latitude=-80, max_latitude=-20)
    assert (south.steps.lat < 0).all() and south.steps.track_id.nunique() == 1
    assert (south.basins.latitude < 0).all()
    assert track(both).steps.empty


@needs_shtns
def test_mirrored_and_scaled_trackers_agree(scene):
    base, tracker = PacketTracker().run(scene.v).steps, PacketTracker()
    double = tracker.scaled(2.0).run(scene.v * 2).steps
    np.testing.assert_allclose(double.lon, base.lon)
    flipped = scene.v.assign_coords(latitude=-scene.v.latitude).sortby("latitude", ascending=False)
    mirror = tracker.mirrored().run(flipped).steps
    np.testing.assert_allclose(mirror.lat, -base.lat)


@needs_shtns
def test_repeated_time_fails_loudly():
    with pytest.raises(ValueError, match="time must increase"):
        track(build("S35", "duplicated").v)


@needs_shtns
def test_adapter_keeps_merges_and_splits_only(scene):
    out = track(scene.v)
    assert set(packet_trackset(out).events.kind) <= {"merge", "split"}


def test_packet_settings_survive_yaml():
    config = configured(monogenic_wavenumbers=(5, 20), marker_persistence_keep=1.5,
                        amplitude_field="zimin_zonal", spatial_smoothing="gaussian",
                        smoothing_hours=12.0, marker_floor=8.0, link_vmax=50.0)
    restored = WaperConfig.from_yaml(config.to_yaml())
    assert dataclasses.asdict(restored) == dataclasses.asdict(config)
    assert restored.monogenic_wavenumbers == (5, 20)
