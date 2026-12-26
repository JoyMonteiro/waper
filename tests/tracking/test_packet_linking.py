"""Linking on hand-made markers with known answers."""
import numpy as np
import pytest

from waper.tracking.packets.linking import KM_PER_DEG, LinkSettings, assign, link
from waper.tracking.packets.markers import NO_BASIN, Markers

LAT, LON = np.arange(88.75, 0, -2.5), np.arange(0, 360, 2.5)


def markers(*points, reach=20.0):
    """Points (lon, lat, value, persistence); pixels within ``reach`` belong to the nearest."""
    lon, lat, value, persistence = (np.array(x, float) for x in zip(*points, strict=True)) if points else (
        np.empty(0),) * 4
    basin = np.full((LAT.size, LON.size), NO_BASIN)
    parent = np.full(len(points), -1)
    if points:
        d = np.abs((LON[None, None] - lon[:, None, None] + 180) % 360 - 180)
        d = np.hypot(d, LAT[None, :, None] - lat[:, None, None])
        basin = np.where(d.min(axis=0) <= reach, d.argmin(axis=0), NO_BASIN)
        for i in range(len(points)):
            others = [j for j in range(len(points)) if value[j] > value[i]]
            if others:
                parent[i] = min(others, key=lambda j: abs((lon[j] - lon[i] + 180) % 360 - 180))
    return Markers(lon, lat, value, persistence, parent, basin)


def run(sequence, dt=6, **settings):
    times = np.datetime64("2000-01-01T00", "ns") + np.arange(len(sequence)) * np.timedelta64(dt, "h")
    return link(sequence, times, LAT, LON, LinkSettings(**settings))


def moving(start, speed, n, lat=50.0, value=30.0, dt=6):
    """Longitudes of a packet with ``speed`` in m/s."""
    rate = speed * 3.6 / (KM_PER_DEG * np.cos(np.deg2rad(lat)))
    return [((start + rate * dt * k) % 360, lat, value, value) for k in range(n)]


@pytest.mark.parametrize("speed", [-20, 0, 25, 45])
def test_one_packet_is_one_track_whatever_its_speed(speed):
    out = run([markers(p) for p in moving(300, speed, 20)])
    assert out.steps.track_id.nunique() == 1 and len(out.steps) == 20
    assert not out.steps.coasted.any()
    assert list(out.events.kind) == []


def test_two_packets_passing_at_different_latitudes_keep_their_identity():
    a, b = moving(100, 10, 20, lat=30), moving(60, 40, 20, lat=60)
    out = run([markers(p, q) for p, q in zip(a, b, strict=True)])
    assert out.steps.track_id.nunique() == 2
    assert (out.steps.groupby("track_id").lat.nunique() == 1).all()


def test_nothing_is_linked_beyond_the_gate():
    out = run([markers((100, 50, 30, 30)), markers((150, 50, 30, 30))], dt=1)
    assert out.steps.track_id.nunique() == 2


def test_a_short_gap_is_bridged_and_flagged():
    seq = [markers(p) for p in moving(100, 20, 12)]
    seq[5] = seq[6] = markers()
    out = run(seq, max_gap_hours=12)
    assert out.steps.track_id.nunique() == 1 and len(out.steps) == 12
    assert list(np.nonzero(out.steps.coasted)[0]) == [5, 6]
    expected = [p[0] for p in moving(100, 20, 12)]
    np.testing.assert_allclose(out.steps.lon, expected, atol=1e-6)
    assert out.events.empty


def test_a_long_gap_ends_the_track_where_it_was_last_seen():
    seq = [markers(p) for p in moving(100, 20, 14)]
    seq[5:8] = [markers()] * 3
    out = run(seq, max_gap_hours=12)
    assert out.steps.track_id.nunique() == 2 and not out.steps.coasted.any()
    assert list(out.events.kind) == ["lysis", "genesis"]
    assert out.events.time[0] == np.datetime64("2000-01-02T06")  # the first step without it


def test_a_weak_marker_continues_a_track_but_does_not_start_one():
    weak = [(lon, lat, 20.0, 3.0) for lon, lat, *_ in moving(100, 20, 6)]
    assert run([markers(p) for p in weak], persistence=5).steps.empty
    strong_then_weak = [markers(p) for p in moving(100, 20, 6)[:3] + weak[3:]]
    out = run(strong_then_weak, persistence=5)
    assert len(out.steps) == 6 and out.steps.track_id.nunique() == 1


def test_a_marker_that_disappears_in_a_basin_has_merged():
    a, b = moving(100, 10, 10, value=35), moving(60, 40, 10, value=25)
    seq = [markers(p, q) if k < 5 else markers(p) for k, (p, q) in enumerate(zip(a, b, strict=True))]
    out = run(seq)
    event, = out.events.itertuples()
    assert (event.kind, event.other_track_id) == ("merge", 1)
    assert event.time == np.datetime64("2000-01-02T06")
    assert out.steps.groupby("track_id").size().to_dict() == {1: 10, 2: 5}


def test_a_marker_born_in_a_basin_has_split_off():
    a, b = moving(100, 10, 10, value=35), moving(90, 40, 10, value=25)
    seq = [markers(p, q) if k >= 2 else markers(p) for k, (p, q) in enumerate(zip(a, b, strict=True))]
    out = run(seq)
    event, = out.events.itertuples()
    assert (event.kind, event.track_id, event.other_track_id) == ("split", 2, 1)
    assert event.time == np.datetime64("2000-01-01T12")


def test_basins_carry_the_track_ids():
    a, b = moving(100, 10, 3), moving(200, 10, 3)
    out = run([markers(p, q) for p, q in zip(a, b, strict=True)])
    assert set(np.unique(out.basins)) == {0, 1, 2}
    row = np.abs(LAT - 50).argmin()
    for step in out.steps.itertuples():
        k = int((step.time - out.steps.time[0]) / np.timedelta64(6, "h"))
        assert out.basins[k, row, round(step.lon / 2.5) % 144] == step.track_id


def test_assignment_does_not_trade_a_sure_pair_for_an_extra_one():
    # track 0 sits on marker 0; track 1 has ended; marker 1 is new and far from both
    distance = np.array([[0.0, 1500.0], [1000.0, 9000.0]])
    assert assign(distance, np.array([1800.0, 1800.0])) == [(0, 0)]


def test_a_lost_track_does_not_take_the_marker_of_a_live_one():
    # row 1 has been lost for a while: its gate is wide, but marker 0 is where row 0 is expected
    distance = np.array([[0.0], [900.0]])
    assert assign(distance, np.array([1800.0, 3100.0])) == [(0, 0)]


def test_no_markers_and_bad_times():
    assert run([markers()] * 4).steps.empty
    with pytest.raises(ValueError, match="increase"):
        t = np.array(["2000-01-01", "2000-01-01"], dtype="datetime64[ns]")
        link([markers()] * 2, t, LAT, LON)
