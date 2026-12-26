"""The bars of plan §6 as code: they pass what they should and fail what they should."""
import pytest

from benchmarks.bars import check, gate_g1

GOOD = {"fragmentation": 0, "id_switches": 0, "weld_rate": 0.0, "n_tracks": 1, "n_truth": 1,
        "n_missed": 0, "c_g_rel_error": 0.05, "centre_rmse_deg": 2.0, "event_f1": 1.0,
        "tracks_ge_48h": 0, "recall": 1.0, "precision": 1.0, "idf1": 1.0, "track_pod": 1.0,
        "track_far": 0.0}


@pytest.mark.parametrize("scene,change", [
    ("S01/default", {"fragmentation": 1}), ("S01/default", {"n_tracks": 2}),
    ("S01/default", {"c_g_rel_error": 0.11}), ("S01/default", {"c_g_rel_error": None}),
    ("S01/default", {"centre_rmse_deg": 5.1}), ("S01/default", {"n_missed": 1}),
    ("S07/depth_0.4_seed_0", {"id_switches": 1}), ("S13/sep_1.5_valley_50", {"weld_rate": 0.5}),
    ("S13/sep_1.5_valley_50", {"weld_rate": None}), ("S14/default", {"event_f1": 0.0}),
    ("S13/sep_1.5_valley_50", {"n_missed": 1}), ("S16/default", {"n_missed": 1}),
    ("S16/default", {"weld_rate": 0.5}), ("S29/default", {"fragmentation": 1}),
    ("S29/default", {"centre_rmse_deg": 5.1}), ("S19/seed_1001", {"idf1": 0.84}),
    ("S19/seed_1002", {"track_pod": 0.83}), ("S19/seed_1003", {"track_far": 0.21}),
    ("S19/seed_1003", {"idf1": None}),
    ("S27/rms_5", {"tracks_ge_48h": 1}), ("S18/default", {"fragmentation": 1}),
    ("S31/dateline", {"idf1": 0.97}),
])
def test_each_bar_can_fail(scene, change):
    twin = GOOD if scene.startswith("S31") else None
    assert check(scene, GOOD, twin)["passed"] is True
    assert check(scene, {**GOOD, **change}, twin)["passed"] is False


@pytest.mark.parametrize("scene", ["S13/sep_1_valley_90", "S13/sep_3_valley_25", "S08/fade_6h",
                                   "S27/rms_12"])
def test_scenes_without_a_bar_are_not_judged(scene):
    assert check(scene, GOOD, None)["passed"] is None


def test_failing_loudly_on_a_repeated_time_is_a_pass():
    assert check("S35/duplicated", {"error": "ValueError: ..."}, GOOD)["passed"] is True
    assert check("S35/missing", {"error": "ValueError: ..."}, GOOD)["passed"] is False


def test_gate_g1_needs_both_failures():
    weld, frag = {"weld_rate": 0.5}, {"fragmentation": 2}
    base = {"S13/a": GOOD, "S13/b": GOOD, "S07/a": GOOD}
    assert gate_g1({**base, "S13/b": {**GOOD, **weld}, "S07/a": {**GOOD, **frag}})["passed"]
    assert not gate_g1({**base, "S13/b": {**GOOD, **weld}})["passed"]
    assert not gate_g1({**base, "S07/a": {**GOOD, **frag}})["passed"]
