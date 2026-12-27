"""The metamorphic runner must pass an equivariant tracker and catch one that is not."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from waper.evaluation.metamorphic import PROPERTIES, agreement, run_property
from waper.evaluation.trackset import TrackSet
from waper.synthetic.scenarios import build


@dataclass(frozen=True)
class ArgmaxTracker:
    """One track at the largest |v|: equivariant by construction. ``flaw`` breaks a symmetry."""

    floor: float = 15.0
    flaw: str = ""
    name: str = "argmax"

    def config(self):
        return {"floor": self.floor}

    def scaled(self, factor):
        return self if self.flaw == "M7" else replace(self, floor=self.floor * factor)

    def mirrored(self):
        return self

    def run(self, v):
        rows = []
        for i, frame in enumerate(v):
            a = np.abs(frame.values)
            if self.flaw == "M4":
                a = a[:, :72]
            j, k = np.unravel_index(a.argmax(), a.shape)
            if a[j, k] < self.floor:
                continue
            ident = i // 5 if self.flaw == "M2" else 0
            rows.append((ident, frame.time.values, float(v.longitude[k]), float(v.latitude[j]),
                         float(a[j, k])))
        return TrackSet(pd.DataFrame(rows, columns=["track_id", "time", "lon", "lat", "amplitude"]))


@pytest.fixture(scope="module")
def v():
    return build("S02", dt_hours=3.0, res=1.25).v


@pytest.mark.parametrize("name", PROPERTIES)
def test_equivariant_tracker_agrees_with_itself(v, name):
    result = run_property(name, ArgmaxTracker(), v)
    assert min(result.values()) >= 0.95, result


@pytest.mark.parametrize("name", ["M2", "M4"])
def test_flawed_tracker_is_caught(v, name):
    assert min(run_property(name, ArgmaxTracker(flaw=name), v).values()) < 0.9


def test_scaling_flaw_is_caught():
    faint = build("S12", "peak_12").v
    assert min(run_property("M7", ArgmaxTracker(floor=15.0, flaw="M7"), faint).values()) < 0.5


def test_agreement_of_two_empty_runs_is_perfect():
    assert agreement(TrackSet.empty(), TrackSet.empty()) == 1.0
