"""Metrics on hand-built trackers whose faults are known exactly."""
import numpy as np
import pandas as pd
import pytest

from waper.evaluation.metrics import pool, score
from waper.evaluation.trackset import TrackSet
from waper.synthetic.packets import KinematicPacket
from waper.synthetic.scenarios import build
from waper.synthetic.scene import Grid, compose, to_time


@pytest.fixture(scope="module")
def two():
    """Two strong packets, 180° apart, for 6 days (25 steps)."""
    a = KinematicPacket(1, 20, 50, 20, 8, 7, 35)
    b = KinematicPacket(2, 200, 40, 25, 8, 7, 35)
    return compose("two", [a, b], Grid(days=6)).truth


def perfect(truth, scored_only=True):
    p = truth.packets
    if scored_only:
        p = p[p.detectable & ~p.dont_care]
    return pd.DataFrame({"track_id": p.packet_id, "time": p.time, "lon": p.lon_c,
                         "lat": p.lat_c, "amplitude": p.amplitude}).reset_index(drop=True)


def cut(steps, track_id, after_step, new_id):
    """Give ``track_id`` a new id from its ``after_step``-th step on."""
    out = steps.copy()
    idx = out.index[out.track_id == track_id][after_step:]
    out.loc[idx, "track_id"] = new_id
    return out


def test_perfect_tracker(two):
    s = score(two, TrackSet(perfect(two)))
    for key in ("recall", "precision", "idf1", "track_pod"):
        assert s[key] == 1.0
    for key in ("fragmentation", "id_switches", "weld_rate", "track_far", "jump_fraction"):
        assert s[key] == 0
    assert s["centre_rmse_deg"] == pytest.approx(0, abs=1e-9)
    assert s["c_g_rel_error"] == pytest.approx(0, abs=1e-6)
    assert s["n_tracks"] == 2 and s["n_missed"] == 0


def test_fragmented_tracker(two):
    s = score(two, TrackSet(cut(perfect(two), 1, 10, 9)))
    assert s["fragmentation"] == 1 and s["id_switches"] == 1
    assert s["weld_rate"] == 0 and s["recall"] == 1.0
    # best assignment keeps 25 steps of packet 2 and the longer 15 of packet 1
    assert s["idf1"] == pytest.approx(2 * 40 / (50 + 50))


def test_welded_tracker(two):
    """One id covers packet 1 for 10 steps and then jumps to packet 2."""
    st = perfect(two)
    first = st[st.track_id == 1].iloc[:10]
    then = st[st.track_id == 2].iloc[10:].assign(track_id=1)
    s = score(two, TrackSet(pd.concat([first, then], ignore_index=True)))
    assert s["weld_rate"] == 1.0
    assert s["fragmentation"] == 0
    assert s["jump_fraction"] == pytest.approx(1 / 24)
    assert s["recall"] == 0.5


def test_id_switching_tracker(two):
    st = perfect(two)
    late = st.time > to_time(60)
    st.loc[late, "track_id"] = st.loc[late, "track_id"].map({1: 2, 2: 1})
    s = score(two, TrackSet(st))
    assert s["id_switches"] == 2 and s["weld_rate"] == 1.0 and s["fragmentation"] == 2


def test_missing_packet_and_invented_track(two):
    st = perfect(two)
    st = st[st.track_id == 1]
    ghost = st.assign(track_id=7, lon=(st.lon + 90) % 360)
    s = score(two, TrackSet(pd.concat([st, ghost], ignore_index=True)))
    assert s["recall"] == 0.5 and s["precision"] == 0.5
    assert s["track_pod"] == 0.5 and s["track_far"] == 0.5 and s["n_missed"] == 1


def test_a_centre_outside_the_packet_does_not_match(two):
    st = perfect(two)
    assert score(two, TrackSet(st.assign(lon=(st.lon + 24.9) % 360)))["recall"] == 1.0
    assert score(two, TrackSet(st.assign(lon=(st.lon + 25.1) % 360)))["recall"] == 0.0
    assert score(two, TrackSet(st.assign(lat=st.lat + 15.1)))["recall"] == 0.0


def test_dont_care_steps_neither_help_nor_hurt():
    truth = build("S09").truth
    full, core = TrackSet(perfect(truth, scored_only=False)), TrackSet(perfect(truth))
    for s in (score(truth, full), score(truth, core)):
        assert s["recall"] == s["precision"] == s["idf1"] == 1.0


def test_genesis_and_lysis_errors_are_signed_hours():
    truth = build("S09").truth
    st = perfect(truth, scored_only=False)
    ev = truth.events.set_index("kind").time
    t0, t1 = ev["genesis"], ev["lysis"]
    st = st[(st.time >= t0 + pd.Timedelta(hours=12)) & (st.time <= t1 - pd.Timedelta(hours=6))]
    s = score(truth, TrackSet(st))
    assert 12 <= s["genesis_error_h"] < 18 and -12 < s["lysis_error_h"] <= -6


def test_speed_error_is_measured_against_the_truth(two):
    st = perfect(two)
    hours = (st.time - st.time.min()) / pd.Timedelta(hours=1)
    per_hour = np.rad2deg(2.0 * 3600 / (6.371e6 * np.cos(np.deg2rad(50))))
    fast = st.assign(lon=(st.lon + per_hour * (hours - 72)) % 360)[st.track_id == 1]
    s = score(two, TrackSet(fast))
    assert s["c_g_error_ms"] == pytest.approx(2.0, abs=0.01)
    assert s["c_g_rel_error"] == pytest.approx(0.1, abs=0.001)


def test_merge_is_scored_by_time_and_is_not_a_weld():
    truth = build("S14").truth
    ev = truth.events[truth.events.kind == "merge"].iloc[0]
    st = perfect(truth)
    events = pd.DataFrame([{"time": ev.time + pd.Timedelta(hours=6), "kind": "merge",
                            "track_id": 2, "other_track_id": 1}])
    assert score(truth, TrackSet(st, events))["event_f1"] == 1.0
    late = events.assign(time=ev.time + pd.Timedelta(hours=18))
    assert score(truth, TrackSet(st, late))["event_f1"] == 0.0
    assert score(truth, TrackSet(st))["event_f1"] == 0.0
    # the weak packet's id carrying on along the strong one at the merge is no weld, but the
    # same change of packet two days later is
    weak = st[st.track_id == 2]
    strong = st[(st.track_id == 1) & (st.time > weak.time.max())]
    assert score(truth, TrackSet(pd.concat([weak, strong.assign(track_id=2)])))["weld_rate"] == 0
    early = weak.iloc[:3]
    strong = st[(st.track_id == 1) & (st.time > early.time.max())]
    assert score(truth, TrackSet(pd.concat([early, strong.assign(track_id=2)])))["weld_rate"] == 1


def test_one_object_over_two_packets_is_a_span():
    truth = build("S13", "sep_1.5_valley_50").truth
    p = truth.packets
    west, east = p[p.packet_id == 1], p[p.packet_id == 2]
    mid = pd.DataFrame({"track_id": 1, "time": west.time.values,
                        "lon": (west.lon_c.values + 10) % 360, "lat": 50.0, "amplitude": 35.0})
    wide = mid.assign(lon_west=west.lon_c.values - 5, lon_east=west.lon_c.values + 60,
                      lat_south=40.0, lat_north=60.0)
    assert len(east) and score(truth, TrackSet(wide))["span_rate"] == 1.0
    assert score(truth, TrackSet(wide.assign(lon_east=wide.lon_west + 20)))["span_rate"] == 0.0
    assert score(truth, TrackSet(mid))["span_rate"] is None
    # crests on one grid row give an extent without height; the 15° latitude gate still applies
    flat = wide.assign(lat_south=48.75, lat_north=48.75)
    assert score(truth, TrackSet(flat))["span_rate"] == 1.0
    assert score(truth, TrackSet(flat.assign(lat_south=20.0, lat_north=20.0)))["span_rate"] is None


def test_no_truth_and_no_tracks():
    truth = build("S27").truth
    s = score(truth, TrackSet.empty())
    assert s["n_tracks"] == 0 and s["recall"] is None and s["idf1"] is None
    ghost = TrackSet(pd.DataFrame({"track_id": 1, "time": to_time(np.arange(0, 60, 6)),
                                   "lon": 10.0, "lat": 50.0, "amplitude": 20.0}))
    s = score(truth, ghost)
    assert s["track_far"] == 1.0 and s["precision"] == 0.0 and s["tracks_ge_48h"] == 1


def test_pooling_adds_counts_rather_than_averaging_ratios(two):
    good = score(two, TrackSet(perfect(two)))
    st = perfect(two)
    bad = score(two, TrackSet(st[st.track_id == 1].iloc[:5]))
    both = pool([good, bad])
    assert both["recall"] == pytest.approx(55 / 100)
    assert both["track_pod"] == pytest.approx(2 / 4)
    assert both["idf1"] == pytest.approx(2 * 55 / (100 + 55))


def test_trackset_rejects_bad_tables(two):
    st = perfect(two)
    with pytest.raises(ValueError, match="column"):
        TrackSet(st.drop(columns="lon"))
    with pytest.raises(ValueError, match="twice"):
        TrackSet(pd.concat([st, st.assign(lon=0.0)], ignore_index=True))


def test_lineage_speed_error(two):
    lin = two.lineages.rename(columns={"packet_id": "track_id"})[
        ["track_id", "lineage_id", "time", "lon", "lat"]]
    s = score(two, TrackSet(perfect(two), lineages=lin))
    assert s["c_p_error_ms"] == pytest.approx(0, abs=1e-6)
    assert score(two, TrackSet(perfect(two)))["c_p_error_ms"] is None
