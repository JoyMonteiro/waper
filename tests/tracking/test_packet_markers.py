"""Persistence markers on analytic fields."""
import numpy as np
import pytest

from waper.tracking.packets.markers import NO_BASIN, find_markers

LAT, LON = np.arange(88.75, 0, -2.5), np.arange(0, 360, 2.5)


def bump(lon0, lat0, peak, width=15.0, height=10.0):
    d = (LON[None] - lon0 + 180) % 360 - 180
    return peak * np.exp(-((d / width) ** 2) - ((LAT[:, None] - lat0) / height) ** 2)


def pair(valley, gap=60.0, lon0=100.0, west=30.0, east=30.0):
    """Two maxima joined by a ridge that falls to (1 - valley) of the lower one half-way."""
    d = (LON - lon0 + 180) % 360 - 180
    x = np.clip(d / gap, 0, 1)
    top = west + (east - west) * x
    line = top - min(west, east) * valley * np.sin(np.pi * x) ** 2
    outside = np.where(d < 0, d, np.where(d > gap, d - gap, 0))
    return np.outer(np.exp(-(((LAT - 48.75) / 10) ** 2)), line * np.exp(-((outside / 15) ** 2)))


def find(field, h=5.0, floor=14.0, **kw):
    return find_markers(field, LAT, LON, persistence=h, floor=floor, **kw)


def test_one_bump_is_one_marker_with_one_basin():
    m = find(bump(100, 48.75, 30))
    assert (len(m), m.lon[0], m.lat[0], m.parent[0]) == (1, 100, 48.75, -1)
    assert m.value[0] == pytest.approx(30)
    field = bump(100, 48.75, 30)
    assert np.array_equal(m.basin >= 0, (field >= 14) & (np.abs(LAT) >= 20)[:, None])


@pytest.mark.parametrize("valley,expected", [(0.1, 1), (0.15, 1), (0.2, 2), (0.5, 2)])
def test_a_valley_splits_when_it_is_deeper_than_the_persistence(valley, expected):
    # valley of a 30 m/s pair is 30 * valley m/s deep, the persistence threshold is 5
    assert len(find(pair(valley))) == expected


def test_persistence_is_the_depth_of_the_saddle():
    m = find(pair(0.5, east=26.0), h=2.0)
    field = pair(0.5, east=26.0)
    row = np.argmin(np.abs(LAT - 48.75))
    between = field[row, (LON >= 100) & (LON <= 160)]
    assert m.persistence[1] == pytest.approx(26 - between.min(), abs=0.3)
    assert list(m.parent) == [-1, 0]


def test_basins_meet_at_the_valley():
    m = find(pair(0.5))
    row = np.argmin(np.abs(LAT - 48.75))
    left, right = m.basin[row, LON == 107.5][0], m.basin[row, LON == 152.5][0]
    assert left != right and NO_BASIN not in (left, right)
    # and the outer flank of either packet is its own, also below the height of the saddle
    assert m.basin[row, LON == 90][0] == left
    assert m.basin[row, LON == 170][0] == right


def test_a_dropped_marker_leaves_its_basin_to_its_parent():
    m = find(pair(0.5, east=26.0))
    both = m.owners(np.array([7, 9]))
    one = m.owners(np.array([7, 0]))
    assert set(np.unique(both)) == {0, 7, 9}
    assert set(np.unique(one)) == {0, 7}
    assert np.array_equal(both > 0, one > 0)


@pytest.mark.parametrize("shift", [0, 32, 104])
def test_nothing_depends_on_where_the_longitudes_wrap(shift):
    field = pair(0.5, east=26.0)
    a, b = find(field), find(np.roll(field, shift, axis=1))
    np.testing.assert_allclose((a.lon + 2.5 * shift) % 360, b.lon)
    np.testing.assert_allclose(a.persistence, b.persistence)
    assert np.array_equal(np.roll(a.basin, shift, axis=1), b.basin)


def test_floor_and_persistence_are_separate_conditions():
    assert len(find(bump(100, 48.75, 15))) == 1  # above the floor, and 5 above what surrounds it
    assert len(find(bump(100, 48.75, 13))) == 0
    raised = 12 + bump(100, 48.75, 4)
    assert len(find(raised)) == 0  # above the floor, but only 4 above its surroundings


def test_nothing_poleward_of_the_limit():
    polar = bump(200, 86, 60, width=40, height=8)
    m = find(bump(100, 48.75, 30) + polar)
    assert list(m.lon) == [100]  # neither the polar maximum nor its cut flank at 75°
    assert (m.basin[np.abs(LAT) > 75] == NO_BASIN).all()
    assert (m.basin[:, LON == 200] == NO_BASIN).all()


def test_southern_latitudes():
    m = find_markers(bump(100, 48.75, 30)[::-1], -LAT[::-1], LON, persistence=5, floor=14)
    assert list(m.lat) == [-48.75]


def test_a_plateau_is_at_most_one_marker():
    assert len(find(np.minimum(bump(100, 48.75, 40), 25))) == 1


def test_empty_field():
    m = find(np.zeros((LAT.size, LON.size)))
    assert len(m) == 0 and (m.basin == NO_BASIN).all()
    assert (m.owners(np.empty(0, dtype=int)) == 0).all()
