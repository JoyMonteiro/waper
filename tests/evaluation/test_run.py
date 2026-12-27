"""The benchmark command: scorecard layout, and sealed seeds stay sealed."""
import json

import pytest

import benchmarks.run as run
from waper.evaluation.metrics import score
from waper.evaluation.trackset import TrackSet
from waper.synthetic.scenarios import build


@pytest.fixture
def canned(monkeypatch):
    """Every scene scores the same, so that no tracker has to run."""
    truth = build("S01").truth
    p = truth.packets
    steps = p.rename(columns={"packet_id": "track_id", "lon_c": "lon", "lat_c": "lat"})
    result = {**score(truth, TrackSet(steps)), "meta": {}}
    monkeypatch.setattr(run, "_score", lambda task: (task[0], dict(result)))


def test_scorecard_covers_the_catalogue_and_renders(canned):
    card = run.run_synthetic(map, ("legacy", None), fast=False, sealed=False)
    assert len(card["scenes"]) > 80 and card["zoo_dev"]["scenes"] == 100
    assert "zoo_sealed" not in card
    assert card["gate_g1"]["passed"] is False  # a perfect tracker cannot open the gate
    assert not any(k.startswith("_") for k in card["scenes"]["S01/default"])
    card["provenance"] = {"tracker": "t", "suite": "s", "date": "d", "commit": "c" * 40}
    assert "S13/sep_1.5_valley_50" in run.to_markdown(json.loads(json.dumps(card)))


def test_sealed_seeds_only_appear_pooled(canned):
    card = run.run_synthetic(map, ("legacy", None), fast=False, sealed=True)
    assert card["zoo_sealed"]["scenes"] == 100
    text = json.dumps(card)
    assert "zoo/99" in text
    assert not any(f"zoo/{s}" in text for s in range(100, 200))


def test_fast_subset_is_the_plans(canned):
    card = run.run_synthetic(map, ("legacy", None), fast=True, sealed=False)
    assert {m["kind"] for m in card["scenes"].values()} == {"P"}
    assert card["zoo_dev"]["scenes"] == 20
    assert not any("deg" in s and s != "S34/2.5deg_6h" for s in card["scenes"])


def test_southern_scenes_are_run_with_the_southern_configuration():
    _, m = run._score(("S33/S01", ("legacy", None)))
    assert "error" not in m and m["recall"] > 0.5


def _truth_as_tracks(truth):
    p = truth.packets[truth.packets.amplitude > 0.8 * 20]
    steps = p.rename(columns={"packet_id": "track_id", "lon_c": "lon", "lat_c": "lat"})
    events = truth.events[truth.events.kind.isin(["merge", "split"])].rename(
        columns={"packet_id": "track_id", "other_packet_id": "other_track_id"})
    return TrackSet(steps, events)


def test_every_bar_can_be_met():
    """A tracker that returns the truth passes every judged scene and the zoo."""
    from benchmarks.bars import ZOO_BARS, check
    from waper.evaluation.metrics import pool
    from waper.synthetic.scenarios import CATALOGUE, random_scene

    scores = {}
    for name, spec in CATALOGUE.items():
        for variant in spec.variants:
            if name == "S12":
                continue  # no bar, and another detection level
            truth = build(name, variant, res=15.0).truth  # the truth does not depend on the grid
            scores[f"{name}/{variant}"] = score(truth, _truth_as_tracks(truth))
    judged = 0
    for label, m in scores.items():
        name, variant = label.split("/")
        twin = CATALOGUE[name].twins.get(variant)
        verdict = check(label, m, scores[twin] if twin else None)
        judged += verdict["passed"] is not None
        assert verdict["passed"] is not False, (label, verdict["parts"])
    assert judged > 40
    truths = [random_scene(seed, res=15.0).truth for seed in range(10)]
    zoo = pool(score(t, _truth_as_tracks(t)) for t in truths)
    assert zoo["idf1"] >= ZOO_BARS["idf1"] and zoo["track_pod"] >= ZOO_BARS["track_pod"]
    assert zoo["track_far"] <= ZOO_BARS["track_far"] and zoo["event_f1"] == 1.0


def test_errors_name_files_relative_to_the_repository():
    result = run._score(("S35/duplicated", ("packets", None)))[1]
    assert "ValueError" in result["error"]
    assert str(run.Path(run.HERE).parent) not in result["error"]
