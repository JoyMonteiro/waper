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
