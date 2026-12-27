"""Score Joy's 60 blind answers against the label and the votes.

    python scripts/score_blind_pairs.py OUTDIR

The rules are in ``datasets/experiments/2026-12-25-blind-pairs.md``. "No-ish" counts as no; the two other
readings (left out, or yes) are printed beside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

VOTES = ["graph", "envelope", "contours"]
YES = {3, 6, 8, 17, 28, 31, 32, 33, 36, 38, 39, 40, 57}
NOISH = {2, 12, 34}


def overall(t: pd.DataFrame, size: pd.DataFrame, what: str) -> float:
    """Rate over all pairs: the rate in each pile weighted by the pile's size."""
    n = size.groupby("disputed").n.sum()
    return float((t.groupby("disputed")[what].mean() * n).sum() / n.sum())


def report(t: pd.DataFrame, pairs: pd.DataFrame, name: str) -> None:
    t = t.assign(error=t.graph != t.joy, wrong_join=t.graph & ~t.joy, missed=~t.graph & t.joy)
    count = t.groupby("disputed").error.agg(["size", "sum"])
    (na, a), (nd, d) = count.loc[False], count.loc[True]
    p = fisher_exact([[d, nd - d], [a, na - a]], alternative="greater").pvalue
    ci = binomtest(int(a), int(na)).proportion_ci()
    print(f"\n== {name}: {t.joy.sum()} yes, {(~t.joy).sum()} no")
    print(f"1. wrong: disputed {d} of {nd}, agreed {a} of {na}; Fisher one-sided p = {p:.4f}")
    print(f"2. agreed wrong {a / na:.1%} (95% {ci.low:.1%} to {ci.high:.1%})")
    size = pairs.groupby(["map", "disputed"]).size().rename("n").reset_index()
    maps, rng = pairs["map"].unique(), np.random.default_rng(0)
    by_t, by_n = dict(iter(t.groupby("map"))), dict(iter(size.groupby("map")))
    boot = []
    for _ in range(4000):
        draw = rng.choice(maps, len(maps))
        s = pd.concat([by_t[m] for m in draw if m in by_t])
        if s.disputed.nunique() == 2:
            boot.append(overall(s, pd.concat([by_n[m] for m in draw]), "error"))
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"label wrong over all pairs {overall(t, size, 'error'):.1%} (whole maps resampled: {low:.1%} to "
          f"{high:.1%}); wrong joins {overall(t, size, 'wrong_join'):.1%}, missed "
          f"{overall(t, size, 'missed'):.1%}; Joy joins {overall(t, size, 'joy'):.1%}, "
          f"label joins {pairs.graph.mean():.1%}")
    for v in VOTES:
        print(f"  {v:9s} joins {t[v][t.joy].sum():2d} of {t.joy.sum()} yes, {t[v][~t.joy].sum():2d} of "
              f"{(~t.joy).sum()} no")
    print(t.groupby(VOTES).joy.agg(["size", "sum"]).rename(columns={"size": "pairs", "sum": "yes"}).to_string())


def main(out: Path) -> None:
    pairs, t = pd.read_csv(out / "pairs.csv"), pd.read_csv(out / "picks.csv")
    pairs["disputed"] = pairs[VOTES].nunique(axis=1) > 1
    t["joy"] = t.question.isin(YES)
    report(t, pairs, "no-ish as no (the rule)")
    report(t[~t.question.isin(NOISH)], pairs, "no-ish left out")
    report(t.assign(joy=t.joy | t.question.isin(NOISH)), pairs, "no-ish as yes")
    print("\nall pairs by votes:")
    print(pairs.groupby(VOTES).size().to_string())
    show = t[(t.graph != t.joy) | t.joy | t.question.isin(NOISH)]
    print(show.drop(columns=["disputed"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
