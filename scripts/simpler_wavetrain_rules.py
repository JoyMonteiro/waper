"""Which parts of the wavetrain rule earn their place? October 2024, against Joy's grouping.

    PYTHONPATH=.:scripts python scripts/simpler_wavetrain_rules.py OUTDIR

Leaves out one part of ``wavetrain_labels.py`` at a time, then all of them. Post hoc: Joy's grouping
had been scored before. ``wrong`` is the number of pairs joined that Joy keeps apart. "chained" counts
all pairs in a connected set; "direct" only pairs that share a link themselves.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd
from score_wavetrains import JOY, pairs
from wavetrain_labels import DLAT, DLON, HALF_WINDOW, SHARE, labels

RULES = {
    "all parts": {},
    "no longitude limit": {"dlon": 180},
    "no latitude limit": {"dlat": 90},
    "no time window": {"half": 0},
    "neither limit": {"dlon": 180, "dlat": 90},
    "longitude limit only": {"dlat": 90, "half": 0},
    "latitude limit only": {"dlon": 180, "half": 0},
    "an edge now, nothing else": {"dlon": 180, "dlat": 90, "half": 0},
}


def direct(out: Path, dlon=DLON, dlat=DLAT, half=HALF_WINDOW, share=SHARE) -> dict[int, dict]:
    """Pairs that are linked themselves, without chaining."""
    hours = pd.read_csv(out / "hours.csv", parse_dates=["time"])
    edges = pd.read_csv(out / "edges.csv")
    hours["k"] = ((hours.time - hours.time.min()) / pd.Timedelta("1h")).round().astype(int)
    alive = {k: set(g.track) for k, g in hours[hours.k % 3 == 0].groupby("k")}
    good = edges[(edges.dlon <= dlon) & (edges.dlat <= dlat)]
    joined = {k: set(zip(g.a, g.b, strict=True)) for k, g in good.groupby("k")}
    result = {}
    for k in JOY:
        result[k] = {}
        for p in itertools.combinations(sorted(alive[k]), 2):
            steps = [j for j in alive if abs(j - k) <= half and set(p) <= alive[j]]
            result[k][p] = sum(p in joined.get(j, ()) for j in steps) >= share * len(steps)
    return result


def tally(rule: dict[int, dict]) -> str:
    right = wrong = 0
    for k, groups in JOY.items():
        joy = pairs(groups)
        right += sum(joy[p] and rule[k][p] for p in joy)
        wrong += sum(not joy[p] and rule[k][p] for p in joy)
    return f"{right:3d} right {wrong:3d} wrong"


def main(out: Path) -> None:
    total = sum(sum(pairs(g).values()) for g in JOY.values())
    print(f"Joy joins {total} pairs\n{'':28s}{'chained':22s}direct")
    for name, change in RULES.items():
        groups = labels(out, **change)
        print(f"{name:28s}{tally({k: pairs(groups[k]) for k in JOY}):22s}{tally(direct(out, **change))}")
        print("      ", " | ".join("  ".join("-".join(map(str, sorted(g))) for g in groups[k] if len(g) > 1)
                                   for k in JOY))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
