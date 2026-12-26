"""The legacy adapter reports what the tracking graph holds, unimproved."""
import numpy as np
import pytest

from waper.evaluation.legacy import LegacyTracker, graph_nodes
from waper.evaluation.metamorphic import run_property
from waper.evaluation.metrics import score
from waper.synthetic.scenarios import build, downstream_development


@pytest.fixture(scope="module")
def scene():
    return downstream_development(days=3)


@pytest.fixture(scope="module")
def tracks(scene):
    return LegacyTracker().run(scene.v)


def test_steps_are_the_paths_of_the_pruned_tracking_graph(scene, tracks):
    from waper.tracking.tracking_graph import get_track_paths

    waper = LegacyTracker().waper(scene.v)
    paths = get_track_paths(waper._pruned_tracking_graph)
    assert tracks.steps.track_id.nunique() == len(paths)
    assert len(tracks.steps) == sum(len(p) for p in paths)
    assert set(tracks.steps.time) <= set(scene.v.time.values)
    t, feature = paths[0][0]
    info = next(i for i in waper._time_step_data[t].rwp_info.values() if i["rwp_id"] == feature)
    row = tracks.steps[(tracks.steps.track_id == 0)].iloc[0]
    assert row.lon == pytest.approx(info["weighted_longitude"] % 360)
    assert row.lat == pytest.approx(info["weighted_latitude"])


def test_extent_surrounds_the_centre(tracks):
    s = tracks.steps
    width = s.lon_east - s.lon_west
    assert ((width > 0) & (width < 180)).all()
    assert (((s.lon - s.lon_west) % 360) <= width).all()
    assert (s.amplitude >= 20).all()


def test_a_clean_packet_is_found(scene, tracks):
    assert score(scene.truth, tracks)["recall"] > 0.5


def test_empty_field_gives_no_tracks(scene):
    assert LegacyTracker().run(scene.v * 0).steps.empty


def test_scaling_field_and_thresholds_together_changes_nothing(scene, tracks):
    assert min(run_property("M7", LegacyTracker(), scene.v, tracks).values()) == 1.0


def test_southern_configuration():
    south = build("S33", "S01").v.isel(time=slice(0, 8))
    s = LegacyTracker().mirrored().run(south).steps
    assert len(s) and (s.lat < 0).all()


def test_repeated_time_is_kept_once():
    v = build("S35", "duplicated").v
    s = LegacyTracker().run(v).steps
    assert not s.duplicated(["track_id", "time"]).any()


def test_graph_nodes_have_an_azimuth(scene):
    nodes = graph_nodes(LegacyTracker().waper(scene.v))
    assert len(nodes) and nodes.azimuth.between(0, 90).all()
    assert np.median(nodes.azimuth) < 20  # this packet is zonal
