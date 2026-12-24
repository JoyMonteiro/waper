"""The committed baseline still describes the code: neither the scenes nor the tracker moved."""
import json
from pathlib import Path

import pytest

import benchmarks.run as run
from waper.evaluation.legacy import default_config

BASELINE = json.loads((Path(run.HERE) / "baselines" / "legacy.json").read_text())


def test_baseline_used_the_frozen_scenarios_and_the_default_configuration():
    import dataclasses
    import hashlib

    frozen = (run.HERE / "scenarios.yaml").read_bytes()
    assert BASELINE["provenance"]["scenarios_sha256"] == hashlib.sha256(frozen).hexdigest()
    # may have gained settings of other trackers; tuples are lists in the scorecard
    config = json.loads(json.dumps(dataclasses.asdict(default_config())))
    assert BASELINE["provenance"]["config"].items() <= config.items()
    assert BASELINE["provenance"]["uncommitted_code"] is False


def _assert_reproduced(label):
    _, now = run._score((label, ("legacy", None)))
    then = {**BASELINE["scenes"], **BASELINE["zoo_dev_by_seed"]}[label]
    for key, value in run._public(now).items():
        assert value == (pytest.approx(then[key], abs=2e-3) if isinstance(value, float)
                         else then[key]), key


@pytest.mark.parametrize("label", ["S01/default", "S07/depth_0.8_seed_25", "S13/sep_1_valley_50",
                                   "S16/default", "zoo/0"])
def test_sample_of_the_baseline_is_reproduced(label):
    _assert_reproduced(label)


@pytest.mark.slow
@pytest.mark.parametrize("label", [
    *(s for s in BASELINE["scenes"] if not s.startswith(("S34/0.25", "S34/1", "S27"))),
    *(f"zoo/{s}" for s in run.FAST_SEEDS)])
def test_baseline_is_reproduced(label):
    _assert_reproduced(label)
